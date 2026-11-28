// server/agent/tradeMonitor.ts
// Agent 6 – Trade Monitoring & Learning Agent
// Monitors exchange positions, regular open orders, open Algo Orders,
// mark price, unrealized & realized PnL, trading fees, and funding fees.
// Preserves protective exits even when new entries are paused or stopped.
// Starts symbol cooldown on closure and saves completed trade + learning records.

import {
  appendAgentLog,
  getActiveTradeRecord,
  notifyTelegramEvent,
  recordCriticalError,
  recordTradeClosed,
  startSymbolCooldown,
  syncDailyEquity,
  updateOpenTradeMetrics,
  type AgentTradeRecord,
} from './agentStorage.js';
import {
  fetchOpenAlgoOrdersSafe,
  type BinanceRequestFn,
  type DemoCredentials,
} from './executionManager.js';
import type { AccountSnapshotInput } from './riskManager.js';

export interface ExchangePositionSnapshot {
  symbol: string;
  positionSide: string;
  positionAmt: number;
  entryPrice: number;
  markPrice: number;
  unRealizedProfit: number;
  leverage: number;
}

export interface ExchangeStateSnapshot {
  account: AccountSnapshotInput;
  positions: ExchangePositionSnapshot[];
  openOrders: any[];
  algoOrders: any[];
  openOrdersCount: number;
}

const toNum = (v: unknown): number => {
  const n = Number(v);
  return Number.isFinite(n) ? n : 0;
};

function finiteExchangeNumber(value: unknown): number | null {
  if (typeof value !== 'string' && typeof value !== 'number') return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function normalizeExchangeOrderId(value: unknown): string | null {
  if (typeof value === 'number') {
    if (!Number.isSafeInteger(value) || value <= 0) return null;
    return String(value);
  }
  if (typeof value !== 'string' || !/^\d+$/.test(value.trim())) return null;
  const normalized = value.trim().replace(/^0+(?=\d)/, '');
  return /^0+$/.test(normalized) ? null : normalized;
}

/**
 * Called only from the exchange-flat reconciliation branch. It handles only
 * the exact stop/target Algo IDs saved in this trade journal; it never cancels
 * all symbol orders or any order belonging to another trade.
 *
 * NEW orders are canceled individually, then queried again. TRIGGERING/unknown
 * states remain unresolved. TRIGGERED/FINISHED orders are left alone so their
 * exact child order can be reconciled by resolveBotExitOrderIds().
 */
export async function cancelRemainingProtectiveAlgosAfterFlat(
  active: AgentTradeRecord,
  binanceRequest: BinanceRequestFn,
  credentials: DemoCredentials
): Promise<void> {
  const expectedCloseSide = active.side === 'BUY' ? 'SELL' : 'BUY';
  const terminalWithoutChild = new Set(['CANCELED', 'EXPIRED', 'REJECTED']);
  const triggeredWithChild = new Set(['TRIGGERED', 'FINISHED']);
  const mapJournalStatus = (exchangeStatus: string): AgentTradeRecord['stopStatus'] | null => {
    switch (exchangeStatus) {
      case 'CANCELED': return 'CANCELLED';
      case 'EXPIRED': return 'EXPIRED';
      case 'REJECTED': return 'REJECTED';
      case 'TRIGGERED':
      case 'FINISHED': return 'TRIGGERED';
      default: return null;
    }
  };
  const persistAlgoJournalStatus = async (label: string, exchangeStatus: string): Promise<void> => {
    const mapped = mapJournalStatus(exchangeStatus);
    if (label === 'Stop-loss') {
      await updateOpenTradeMetrics(active.id, {
        stopAlgoExchangeStatus: exchangeStatus,
        ...(mapped ? { stopStatus: mapped } : {}),
      });
    } else {
      await updateOpenTradeMetrics(active.id, {
        takeProfitAlgoExchangeStatus: exchangeStatus,
        ...(mapped ? { takeProfitStatus: mapped } : {}),
      });
    }
  };
  const algos = [
    { label: 'Stop-loss', algoId: active.stopAlgoId, clientAlgoId: active.stopClientAlgoId },
    { label: 'Take-profit', algoId: active.targetAlgoId, clientAlgoId: active.targetClientAlgoId },
  ];

  for (const algo of algos) {
    const expectedAlgoId = normalizeExchangeOrderId(algo.algoId);
    const expectedClientAlgoId = typeof algo.clientAlgoId === 'string' ? algo.clientAlgoId : '';
    if (!expectedAlgoId && !expectedClientAlgoId) {
      throw new Error(`${algo.label} Algo has no exact journal ID; protective-order cleanup cannot be verified`);
    }
    if (algo.algoId !== null && algo.algoId !== undefined && !expectedAlgoId) {
      throw new Error(`${algo.label} Algo journal ID is invalid; protective-order cleanup is unresolved`);
    }

    const lookup: Record<string, any> = expectedAlgoId
      ? { algoId: expectedAlgoId }
      : { clientAlgoId: expectedClientAlgoId };
    const queryExactAlgo = async (): Promise<any> => {
      const response = await binanceRequest<any>(
        'GET', '/fapi/v1/algoOrder', lookup, true, credentials
      );
      if (!response || response.symbol !== active.symbol) {
        throw new Error(`${algo.label} Algo lookup returned a missing or different symbol`);
      }
      const returnedAlgoId = normalizeExchangeOrderId(response.algoId);
      if (!returnedAlgoId) {
        throw new Error(`${algo.label} Algo lookup did not return a valid Algo ID`);
      }
      if (expectedAlgoId && returnedAlgoId !== expectedAlgoId) {
        throw new Error(`${algo.label} Algo ID does not match the exact journal ID`);
      }
      if (expectedClientAlgoId && response.clientAlgoId !== expectedClientAlgoId) {
        throw new Error(`${algo.label} clientAlgoId does not match the exact journal ID`);
      }
      if (response.side !== expectedCloseSide || response.positionSide !== active.positionSide) {
        throw new Error(`${algo.label} Algo side/positionSide does not match the tracked trade`);
      }
      return response;
    };

    let response = await queryExactAlgo();
    let status = String(response.algoStatus || 'UNKNOWN').toUpperCase();
    let actualOrderId = normalizeExchangeOrderId(response.actualOrderId);
    await persistAlgoJournalStatus(algo.label, status);

    if (terminalWithoutChild.has(status) && !actualOrderId) continue;
    if (triggeredWithChild.has(status) && actualOrderId) continue;

    if (status !== 'NEW' || actualOrderId) {
      throw new Error(`${algo.label} Algo remains unresolved after the exchange-flat snapshot (status=${status}); recovery stays locked`);
    }

    let cancelError = '';
    try {
      await binanceRequest<any>(
        'DELETE', '/fapi/v1/algoOrder', lookup, true, credentials
      );
    } catch (err: any) {
      // The trigger can race with DELETE. Always re-query the exact Algo before
      // deciding whether cancellation failed or the order became a child order.
      cancelError = err?.message || String(err);
    }

    response = await queryExactAlgo();
    status = String(response.algoStatus || 'UNKNOWN').toUpperCase();
    actualOrderId = normalizeExchangeOrderId(response.actualOrderId);
    await persistAlgoJournalStatus(algo.label, status);

    if (terminalWithoutChild.has(status) && !actualOrderId) continue;
    if (triggeredWithChild.has(status) && actualOrderId) continue;
    if (status === 'NEW') {
      const detail = cancelError ? `; cancel response: ${cancelError}` : '';
      throw new Error(`${algo.label} Algo is still NEW after individual cancellation and exact status re-query${detail}`);
    }
    throw new Error(`${algo.label} Algo did not reach a verifiable terminal/triggered state after cancellation (status=${status}); recovery stays locked`);
  }
}

/**
 * Verify all fills for the exact entry order and account for entry commissions.
 * Entry fees are part of net trade PnL and must not be omitted from learning.
 */
export function verifyEntryFills(
  active: AgentTradeRecord,
  fills: any[],
  now = Date.now()
): number {
  const settlementAsset = String(active.settlementAsset || '').trim();
  const entryOrderId = normalizeExchangeOrderId(active.entryOrderId);
  if (!settlementAsset) throw new Error('Trade journal has no settlement asset; outcome cannot be verified');
  if (!entryOrderId) throw new Error('Trade journal has no valid exact entry order ID');
  if (!Array.isArray(fills) || fills.length === 0 || fills.length >= 1000) {
    throw new Error('Exact entry-order fill history is empty, invalid, or may be truncated');
  }

  const expectedQty = finiteExchangeNumber(active.entryExecutedQuantity);
  if (expectedQty === null || expectedQty <= 0) throw new Error('Journal lacks a valid immutable original entry quantity; automatic entry reconciliation is disabled for this legacy record');
  const earliest = active.openedAt - 5 * 60_000;
  const latest = Math.min(now + 60_000, active.openedAt + 5 * 60_000);
  let totalQty = 0;
  let entryFees = 0;
  const seenTradeIds = new Set<string>();

  for (const fill of fills) {
    if (normalizeExchangeOrderId(fill?.orderId) !== entryOrderId) {
      throw new Error('An entry fill does not match the exact journal entry order ID');
    }
    if (fill?.symbol !== active.symbol) throw new Error('Entry fill symbol mismatch');
    if (fill?.side !== active.side) throw new Error('Entry fill side mismatch');
    if (fill?.positionSide !== active.positionSide) throw new Error('Entry fill positionSide mismatch');

    const tradeId = normalizeExchangeOrderId(fill?.id);
    if (!tradeId || seenTradeIds.has(tradeId)) throw new Error('Entry fill trade ID is missing or duplicated');
    seenTradeIds.add(tradeId);

    const qty = finiteExchangeNumber(fill?.qty);
    const price = finiteExchangeNumber(fill?.price);
    const realized = finiteExchangeNumber(fill?.realizedPnl);
    const commission = finiteExchangeNumber(fill?.commission);
    const fillTime = finiteExchangeNumber(fill?.time);
    if (qty === null || qty <= 0 || price === null || price <= 0 || realized === null ||
        Math.abs(realized) > 1e-8 || commission === null || commission < 0 || fillTime === null) {
      throw new Error('Entry fill contains missing or invalid financial fields');
    }
    if (fillTime < earliest || fillTime > latest) {
      throw new Error('Entry fill timestamp is outside the journal entry window');
    }
    if (fill?.commissionAsset !== settlementAsset || fill?.marginAsset !== settlementAsset) {
      throw new Error('Entry fill commission/margin asset does not match the journal settlement asset');
    }

    totalQty += qty;
    entryFees += commission;
  }

  const quantityTolerance = Math.max(1e-10, expectedQty * 1e-8);
  if (Math.abs(totalQty - expectedQty) > quantityTolerance) {
    throw new Error(`Entry fill quantity mismatch (expected ${expectedQty}, matched ${totalQty})`);
  }
  if (!Number.isFinite(entryFees)) throw new Error('Entry commissions produced an invalid total');
  return entryFees;
}

export interface ResolvedBotExitOrders {
  orderIds: string[];
  executedQtyByOrderId: Record<string, number>;
}

/**
 * Verify a complete close using fills from exact Binance order IDs.
 * Every order's fill total must independently match its exchange executedQty.
 * Funding rows are deliberately rejected: income history does not identify
 * the Hedge position side, so symbol/time matching alone is not sufficient.
 */
export function verifyClosingFills(
  active: AgentTradeRecord,
  closingOrderIds: string[],
  expectedExecutedQtyByOrderId: Record<string, number>,
  fills: any[],
  fundingRows: any[],
  now = Date.now()
): { exitPrice: number; realizedPnl: number; tradingFees: number; fundingFees: number } {
  const settlementAsset = String(active.settlementAsset || '').trim();
  if (!settlementAsset) throw new Error('Trade journal has no settlement asset; outcome cannot be verified');
  if (!Array.isArray(closingOrderIds) || closingOrderIds.length === 0) {
    throw new Error('No exact bot-owned closing order ID was identified');
  }
  const normalizedIds = closingOrderIds.map(normalizeExchangeOrderId);
  if (normalizedIds.some((id) => !id) || new Set(normalizedIds).size !== normalizedIds.length) {
    throw new Error('Closing order IDs are invalid or duplicated');
  }
  const allowedOrderIds = new Set(normalizedIds as string[]);
  if (!expectedExecutedQtyByOrderId || typeof expectedExecutedQtyByOrderId !== 'object') {
    throw new Error('Exchange executed quantity map is missing for exact closing orders');
  }
  const expectedQtyKeys = Object.keys(expectedExecutedQtyByOrderId).sort();
  const allowedQtyKeys = Array.from(allowedOrderIds).sort();
  if (expectedQtyKeys.length !== allowedQtyKeys.length ||
      expectedQtyKeys.some((id, index) => id !== allowedQtyKeys[index])) {
    throw new Error('Per-order executed quantity map does not exactly match the closing order IDs');
  }
  const expectedQtyByOrder = new Map<string, number>();
  for (const id of allowedOrderIds) {
    const orderQty = finiteExchangeNumber(expectedExecutedQtyByOrderId[id]);
    if (orderQty === null || orderQty <= 0) {
      throw new Error(`Closing order ${id} has an invalid exchange executedQty`);
    }
    expectedQtyByOrder.set(id, orderQty);
  }
  if (!Array.isArray(fills) || fills.length === 0) {
    throw new Error('Exact closing-order fill history is empty or may be truncated');
  }

  const expectedSide = active.side === 'BUY' ? 'SELL' : 'BUY';
  const expectedQty = finiteExchangeNumber(active.entryExecutedQuantity);
  if (expectedQty === null || expectedQty <= 0) {
    throw new Error('Journal lacks a valid immutable original entry quantity; automatic closing reconciliation is disabled for this legacy record');
  }

  let totalQty = 0;
  let totalQuote = 0;
  let realizedPnl = 0;
  let tradingFees = 0;
  const seenTradeIds = new Set<string>();
  const fillsPerOrder = new Map<string, number>();
  const quantityPerOrder = new Map<string, number>();

  for (const fill of fills) {
    const orderId = normalizeExchangeOrderId(fill?.orderId);
    if (!orderId || !allowedOrderIds.has(orderId)) {
      throw new Error('A returned fill does not match one of the exact closing order IDs');
    }
    if (fill?.symbol !== active.symbol) throw new Error('Closing fill symbol mismatch');
    if (fill?.side !== expectedSide) throw new Error('Closing fill side mismatch');
    if (fill?.positionSide !== active.positionSide) throw new Error('Closing fill positionSide mismatch');

    const tradeId = normalizeExchangeOrderId(fill?.id);
    if (!tradeId || seenTradeIds.has(tradeId)) throw new Error('Closing fill trade ID is missing or duplicated');
    seenTradeIds.add(tradeId);

    const qty = finiteExchangeNumber(fill?.qty);
    const price = finiteExchangeNumber(fill?.price);
    const fillRealized = finiteExchangeNumber(fill?.realizedPnl);
    const commission = finiteExchangeNumber(fill?.commission);
    const fillTime = finiteExchangeNumber(fill?.time);
    if (qty === null || qty <= 0 || price === null || price <= 0 || fillRealized === null ||
        commission === null || commission < 0 || fillTime === null) {
      throw new Error('Closing fill contains missing or invalid financial fields');
    }
    if (fillTime < active.openedAt - 2_000 || fillTime > now + 60_000) {
      throw new Error('Closing fill timestamp is outside the tracked trade window');
    }
    if (fill?.commissionAsset !== settlementAsset || fill?.marginAsset !== settlementAsset) {
      throw new Error('Closing fill commission/margin asset does not match the journal settlement asset');
    }

    totalQty += qty;
    totalQuote += qty * price;
    realizedPnl += fillRealized;
    tradingFees += commission;
    fillsPerOrder.set(orderId, (fillsPerOrder.get(orderId) || 0) + 1);
    quantityPerOrder.set(orderId, (quantityPerOrder.get(orderId) || 0) + qty);
  }

  for (const orderId of allowedOrderIds) {
    if (!fillsPerOrder.has(orderId)) throw new Error(`No fills were returned for closing order ${orderId}`);
    const expectedOrderQty = expectedQtyByOrder.get(orderId) as number;
    const matchedOrderQty = quantityPerOrder.get(orderId) || 0;
    const orderTolerance = Math.max(1e-10, expectedOrderQty * 1e-8);
    if (Math.abs(matchedOrderQty - expectedOrderQty) > orderTolerance) {
      throw new Error(`Per-order executed quantity mismatch for ${orderId} (exchange=${expectedOrderQty}, fills=${matchedOrderQty})`);
    }
  }

  const quantityTolerance = Math.max(1e-10, expectedQty * 1e-8);
  if (Math.abs(totalQty - expectedQty) > quantityTolerance) {
    throw new Error(`Closing fill quantity mismatch (expected ${expectedQty}, matched ${totalQty})`);
  }

  const previouslyAccruedFunding = finiteExchangeNumber(active.fundingFees);
  if (previouslyAccruedFunding !== null && Math.abs(previouslyAccruedFunding) > 1e-10) {
    throw new Error('Journal contains previously accrued symbol-level funding that cannot be attributed to this position side');
  }
  if (!Array.isArray(fundingRows)) throw new Error('Binance returned an invalid funding history response');
  if (fundingRows.length >= 1000) throw new Error('Funding history may be truncated; reconciliation remains pending');
  if (fundingRows.length > 0) {
    // Funding rows do not identify Hedge positionSide. Do not guess which position received/paid them.
    throw new Error('Funding fee rows exist but cannot be uniquely attributed to this position side');
  }

  const exitPrice = totalQuote / totalQty;
  if (!Number.isFinite(exitPrice) || exitPrice <= 0 || !Number.isFinite(realizedPnl) ||
      !Number.isFinite(tradingFees)) {
    throw new Error('Matched close fills produced invalid financial totals');
  }
  return { exitPrice, realizedPnl, tradingFees, fundingFees: 0 };
}

export async function resolveBotExitOrderIds(
  active: AgentTradeRecord,
  binanceRequest: BinanceRequestFn,
  credentials: DemoCredentials
): Promise<ResolvedBotExitOrders> {
  const terminalOrderStatuses = new Set([
    'FILLED', 'CANCELED', 'EXPIRED', 'EXPIRED_IN_MATCH', 'REJECTED',
  ]);
  const expectedCloseSide = active.side === 'BUY' ? 'SELL' : 'BUY';
  const closingCandidates = new Set<string>();
  const confirmedClosingIds = new Set<string>();
  const confirmedExecutedQtyByOrderId: Record<string, number> = {};

  const queryAndValidateOrder = async (
    lookup: Record<string, any>,
    expectedOrderId: string | null,
    expectedClientOrderId: string | null,
    label: string
  ): Promise<{ orderId: string; executedQty: number } | null> => {
    let order: any;
    try {
      order = await binanceRequest<any>(
        'GET', '/fapi/v1/order', { symbol: active.symbol, ...lookup }, true, credentials
      );
    } catch (err: any) {
      throw new Error(
        `${label} order history is unavailable; Binance may have aged out an unfilled canceled order. Do not assume its status. Use the audited manual evidence-based recovery workflow. ${err?.message || ''}`.trim()
      );
    }
    if (!order || order.symbol !== active.symbol) {
      throw new Error(`${label} order lookup returned a missing or different symbol; manual evidence-based recovery is required`);
    }
    const returnedId = normalizeExchangeOrderId(order.orderId);
    if (!returnedId || (expectedOrderId && returnedId !== expectedOrderId)) {
      throw new Error(`${label} order ID does not match the requested/journal order ID`);
    }
    if (expectedClientOrderId && order.clientOrderId !== expectedClientOrderId) {
      throw new Error(`${label} clientOrderId does not match the journal`);
    }
    if (order.side !== expectedCloseSide) throw new Error(`${label} order side mismatch`);
    if (order.positionSide !== active.positionSide) throw new Error(`${label} order positionSide mismatch`);

    const status = String(order.status || 'UNKNOWN').toUpperCase();
    const executedQty = finiteExchangeNumber(order.executedQty);
    if (executedQty === null || executedQty < 0) {
      throw new Error(`${label} order has missing or invalid executedQty`);
    }
    if (!terminalOrderStatuses.has(status)) {
      throw new Error(`${label} order remains non-terminal (${status}); recovery must stay locked`);
    }
    if (executedQty === 0) return null; // Terminal zero-fill orders are verified but do not contribute close quantity.
    return { orderId: returnedId, executedQty };
  };

  // Query emergency orders even when the numeric order ID was already saved.
  // A terminal zero-fill emergency order must not be added to fill reconciliation.
  const emergencyId = normalizeExchangeOrderId(active.emergencyOrderId);
  if (emergencyId || active.emergencyClientOrderId) {
    const emergencyLookup = emergencyId
      ? { orderId: emergencyId }
      : { origClientOrderId: active.emergencyClientOrderId };
    const emergency = await queryAndValidateOrder(
      emergencyLookup,
      emergencyId,
      active.emergencyClientOrderId || null,
      'Emergency close'
    );
    if (emergency) closingCandidates.add(emergency.orderId);
  }

  // Revalidate all previously recovered actual child-order IDs on every retry.
  for (const value of active.exitOrderIds || []) {
    const id = normalizeExchangeOrderId(value);
    if (id) closingCandidates.add(id);
  }

  // Always re-query both bot-owned conditional Algo orders. Never cancel them here.
  const algos = [
    { algoId: active.stopAlgoId, clientAlgoId: active.stopClientAlgoId },
    { algoId: active.targetAlgoId, clientAlgoId: active.targetClientAlgoId },
  ];
  for (const algo of algos) {
    if (!algo.algoId && !algo.clientAlgoId) continue;
    const lookup: Record<string, any> = algo.algoId
      ? { algoId: algo.algoId }
      : { clientAlgoId: algo.clientAlgoId };
    let response: any;
    try {
      response = await binanceRequest<any>(
        'GET', '/fapi/v1/algoOrder', lookup, true, credentials
      );
    } catch (err: any) {
      throw new Error(
        `Binance algo-order history is unavailable; canceled/expired no-fill Algo history may be retained for only three days. Do not assume the order is terminal. Use the audited manual evidence-based recovery workflow. ${err?.message || ''}`.trim()
      );
    }
    if (!response || response.symbol !== active.symbol) {
      throw new Error('Binance algo-order lookup returned a different or missing symbol; manual evidence-based recovery is required');
    }
    if (algo.algoId && String(response.algoId) !== String(algo.algoId)) {
      throw new Error('Binance algo-order ID does not match the journal');
    }
    if (!algo.algoId && algo.clientAlgoId && response.clientAlgoId !== algo.clientAlgoId) {
      throw new Error('Binance clientAlgoId does not match the journal');
    }
    const algoStatus = String(response.algoStatus || 'UNKNOWN').toUpperCase();
    const actualOrderId = normalizeExchangeOrderId(response.actualOrderId);
    if (actualOrderId) {
      if (!['TRIGGERED', 'FINISHED'].includes(algoStatus)) {
        throw new Error(`Algo order has child order ${actualOrderId} but is not in a terminal triggered state (${algoStatus})`);
      }
      closingCandidates.add(actualOrderId);
    } else if (!['CANCELED', 'EXPIRED', 'REJECTED'].includes(algoStatus)) {
      throw new Error(`Protective algo order remains active or unresolved (status ${algoStatus}); manual recovery is required before finalizing the trade`);
    }
  }

  // Validate the actual exchange order for every stored/triggered child ID.
  // A triggered child with zero terminal fills is ignored; another exact order
  // must still account for the complete tracked position quantity.
  for (const id of closingCandidates) {
    const verified = await queryAndValidateOrder(
      { orderId: id }, id, null, `Closing order ${id}`
    );
    if (verified) {
      confirmedClosingIds.add(verified.orderId);
      confirmedExecutedQtyByOrderId[verified.orderId] = verified.executedQty;
    }
  }

  if (confirmedClosingIds.size === 0) {
    throw new Error('No terminal closing order with executed fills could be recovered; use manual evidence-based recovery if Binance history is unavailable');
  }
  return {
    orderIds: Array.from(confirmedClosingIds),
    executedQtyByOrderId: confirmedExecutedQtyByOrderId,
  };
}

export async function readExchangeSnapshot(
  binanceRequest: BinanceRequestFn,
  credentials: DemoCredentials | null
): Promise<ExchangeStateSnapshot> {
  if (!credentials?.apiKey || !credentials?.apiSecret) {
    return {
      account: {
        connected: false,
        canTrade: false,
        availableBalance: 0,
        totalWalletBalance: 0,
        totalUnrealizedProfit: 0,
      },
      positions: [],
      openOrders: [],
      algoOrders: [],
      openOrdersCount: 0,
    };
  }

  const [acct, accountConfigSettled, posRisk, openOrders, algoOrders] =
    await Promise.all([
      binanceRequest<any>('GET', '/fapi/v3/account', {}, true, credentials),
      binanceRequest<any>(
        'GET',
        '/fapi/v1/accountConfig',
        {},
        true,
        credentials
      ).catch(() => null),
      binanceRequest<any[]>(
        'GET',
        '/fapi/v3/positionRisk',
        {},
        true,
        credentials
      ),
      binanceRequest<any[]>('GET', '/fapi/v1/openOrders', {}, true, credentials),
      fetchOpenAlgoOrdersSafe(binanceRequest, credentials),
    ]);

  const usdtAsset = Array.isArray(acct?.assets)
    ? acct.assets.find((a: any) => a.asset === 'USDT')
    : undefined;

  const totalWalletBalance = toNum(
    usdtAsset?.walletBalance ?? acct?.totalWalletBalance
  );
  const availableBalance = toNum(
    usdtAsset?.availableBalance ?? acct?.availableBalance
  );
  const totalUnrealizedProfit = toNum(acct?.totalUnrealizedProfit);

  if (totalWalletBalance > 0) {
    syncDailyEquity(totalWalletBalance);
  }

  const positions: ExchangePositionSnapshot[] = (
    Array.isArray(posRisk) ? posRisk : []
  )
    .map((p: any) => ({
      symbol: String(p.symbol || ''),
      positionSide: String(p.positionSide || 'BOTH'),
      positionAmt: toNum(p.positionAmt),
      entryPrice: toNum(p.entryPrice),
      markPrice: toNum(p.markPrice),
      unRealizedProfit: toNum(p.unRealizedProfit),
      leverage: toNum(p.leverage) || 1,
    }))
    .filter((p) => Math.abs(p.positionAmt) > 1e-12);

  const regList = Array.isArray(openOrders) ? openOrders : [];
  const algoList = Array.isArray(algoOrders) ? algoOrders : [];

  // Authoritative trading permission comes strictly from GET /fapi/v1/accountConfig.
  const canTrade = accountConfigSettled?.canTrade === true;

  return {
    account: {
      connected: true,
      canTrade,
      availableBalance,
      totalWalletBalance,
      totalUnrealizedProfit,
    },
    positions,
    openOrders: regList,
    algoOrders: algoList,
    openOrdersCount: regList.length + algoList.length,
  };
}

export async function reconcilePositionAndOrders(
  binanceRequest: BinanceRequestFn,
  credentials: DemoCredentials | null,
  cooldownMinutes: number
): Promise<{
  snapshot: ExchangeStateSnapshot;
  activeTradeStillOpen: boolean;
  reconcileNote: string;
}> {
  const snapshot = await readExchangeSnapshot(binanceRequest, credentials);
  const active = getActiveTradeRecord();

  if (!credentials?.apiKey || !credentials?.apiSecret) {
    return {
      snapshot,
      activeTradeStillOpen: Boolean(active),
      reconcileNote: active
        ? `Awaiting Demo reconnect to reconcile ${active.symbol}`
        : 'Monitoring idle (Demo API disconnected)',
    };
  }

  if (!active) {
    if (snapshot.positions.length > 0) {
      const p = snapshot.positions[0];
      return {
        snapshot,
        activeTradeStillOpen: true,
        reconcileNote: `External open Demo position detected: ${p.symbol} (${p.positionAmt})`,
      };
    }
    return {
      snapshot,
      activeTradeStillOpen: false,
      reconcileNote: `Account reconciled · $0 uPnL · ${snapshot.openOrdersCount} open order(s)`,
    };
  }

  // Reconcile the bot-tracked OPEN trade against real Binance Demo state
  const livePos = snapshot.positions.find(
    (p) =>
      p.symbol === active.symbol &&
      (active.positionMode === 'ONE_WAY' || p.positionSide === active.positionSide)
  );

  if (!livePos) {
    // A flat exchange position is not enough. Resolve the actual bot-owned
    // closing order(s), then account for every fill from those exact order IDs.
    let financialsVerified = false;
    let reconciliationError = 'Exact closing-order history was unavailable';
    let realizedPnl = 0;
    let tradingFees = 0;
    let fundingFees = 0;
    let exitPrice: number | null = null;
    let closingOrderIds: string[] = [];
    let closingExecutedQtyByOrderId: Record<string, number> = {};

    try {
      const now = Date.now();
      if (!Number.isFinite(active.openedAt) || active.openedAt <= 0 ||
          active.openedAt < now - 90 * 24 * 60 * 60 * 1000) {
        throw new Error('Trade is outside the reliable Binance user-trade/income-history retention window');
      }
      // The just-read exchange snapshot is flat. Cancel only this trade's exact
      // still-NEW protective Algos, then verify both Algos again before fills.
      await cancelRemainingProtectiveAlgosAfterFlat(active, binanceRequest, credentials);
      const resolvedClosingOrders = await resolveBotExitOrderIds(active, binanceRequest, credentials);
      closingOrderIds = resolvedClosingOrders.orderIds;
      closingExecutedQtyByOrderId = resolvedClosingOrders.executedQtyByOrderId;
      await updateOpenTradeMetrics(active.id, { exitOrderIds: closingOrderIds });

      const entryOrderId = normalizeExchangeOrderId(active.entryOrderId);
      if (!entryOrderId) throw new Error('Journal entry order ID is unavailable; entry commission cannot be verified');
      const entryStartTime = Math.max(0, active.openedAt - 5 * 60_000);
      const entryEndTime = Math.min(now, active.openedAt + 5 * 60_000);
      if (entryEndTime < entryStartTime) throw new Error('Invalid entry-fill history time window');
      const entryFills = await binanceRequest<any[]>(
        'GET',
        '/fapi/v1/userTrades',
        {
          symbol: active.symbol,
          orderId: entryOrderId,
          startTime: entryStartTime,
          endTime: entryEndTime,
          limit: 1000,
        },
        true,
        credentials
      );
      const entryTradingFees = verifyEntryFills(active, entryFills, now);

      const fillResponses = await Promise.all(
        closingOrderIds.map((orderId) =>
          binanceRequest<any[]>(
            'GET',
            '/fapi/v1/userTrades',
            {
              symbol: active.symbol,
              orderId,
              startTime: Math.max(active.openedAt - 2_000, now - 6 * 24 * 60 * 60 * 1000),
              endTime: now,
              limit: 1000,
            },
            true,
            credentials
          )
        )
      );
      if (fillResponses.some((rows) => !Array.isArray(rows) || rows.length >= 1000)) {
        throw new Error('Binance returned invalid or potentially truncated exact-order userTrades history');
      }
      const allFills = (fillResponses as any[][]).reduce((all, rows) => all.concat(rows), [] as any[]);

      const fundingRows = await binanceRequest<any[]>(
        'GET',
        '/fapi/v1/income',
        {
          symbol: active.symbol,
          incomeType: 'FUNDING_FEE',
          startTime: active.openedAt,
          endTime: now,
          limit: 1000,
        },
        true,
        credentials
      );

      const verified = verifyClosingFills(
        active, closingOrderIds, closingExecutedQtyByOrderId, allFills, fundingRows, now
      );
      exitPrice = verified.exitPrice;
      realizedPnl = verified.realizedPnl;
      // Include both entry and exit commissions in net PnL.
      tradingFees = entryTradingFees + verified.tradingFees;
      fundingFees = verified.fundingFees;
      financialsVerified = true;
    } catch (err: any) {
      reconciliationError = err?.message || 'Unable to verify exact Binance closing fills';
    }

    if (!financialsVerified) {
      // Never cancel protective orders during recovery. Keep the trade locked
      // until the exact close and financial history can be independently verified.
      const alreadyPending = active.executionStatus === 'UNCERTAIN_RECOVERY_NEEDED';
      await updateOpenTradeMetrics(active.id, {
        executionStatus: 'UNCERTAIN_RECOVERY_NEEDED',
        ...(closingOrderIds.length > 0 ? { exitOrderIds: closingOrderIds } : {}),
      });
      if (!alreadyPending) {
        recordCriticalError(
          'MONITOR_FINANCIAL_RECONCILIATION',
          `${active.symbol} is flat on the exchange, but exact PnL/fees could not be verified: ${reconciliationError}`,
          active.symbol
        );
        appendAgentLog(
          'AGENT_6_MONITOR',
          'WARN',
          `${active.symbol} is exchange-flat, but exact financial reconciliation is pending. Protective algo orders were left untouched; new entries must remain paused.`,
          active.symbol
        );
      }
      return {
        snapshot,
        activeTradeStillOpen: true,
        reconcileNote: `${active.symbol} is flat on exchange; exact financial history is unverified. Recovery remains pending.`,
      };
    }

    const closed = await recordTradeClosed(active.id, {
      status: 'CLOSED',
      exitPrice,
      realizedPnl,
      tradingFees,
      fundingFees,
      closeReason: 'EXCHANGE_FLAT_EXACT_ORDER_RECONCILED',
      executionStatus: 'CLOSED',
      financialsVerified: true,
    });

    await startSymbolCooldown(active.symbol, cooldownMinutes);

    const netPnl = closed?.netPnl ?? realizedPnl - tradingFees + fundingFees;
    appendAgentLog(
      'AGENT_6_MONITOR',
      'TRADE',
      `${active.symbol} closed on exchange · exact fills=${closingOrderIds.join(',')} · realized=${realizedPnl.toFixed(4)} ${active.settlementAsset} · fees=${tradingFees.toFixed(4)} · funding=${fundingFees.toFixed(4)} · net=${netPnl.toFixed(4)} ${active.settlementAsset} · ${cooldownMinutes}m cooldown started`,
      active.symbol
    );

    void notifyTelegramEvent(
      'POSITION_CLOSED',
      `${active.symbol} ${active.side} closed @ $${exitPrice!.toFixed(4)}\nNet PnL: ${netPnl >= 0 ? '+' : ''}${netPnl.toFixed(4)} ${active.settlementAsset} (Realized ${realizedPnl.toFixed(4)}, Fees ${tradingFees.toFixed(4)}, Funding ${fundingFees.toFixed(4)})`
    );

    return {
      snapshot,
      activeTradeStillOpen: false,
      reconcileNote: `Closed ${active.symbol} reconciled from exact order fills (net ${netPnl >= 0 ? '+' : ''}${netPnl.toFixed(2)})`,
    };
  }

  // Still open: reconcile mark price, unrealized PnL, and protective Algo Order status
  const matchingAlgos = snapshot.algoOrders.filter(
    (o: any) => o.symbol === active.symbol
  );
  const slAlive = matchingAlgos.some(
    (o: any) =>
      o.clientAlgoId === active.stopClientAlgoId ||
      (active.stopAlgoId && String(o.algoId) === String(active.stopAlgoId))
  );
  const tpAlive = matchingAlgos.some(
    (o: any) =>
      o.clientAlgoId === active.targetClientAlgoId ||
      (active.targetAlgoId && String(o.algoId) === String(active.targetAlgoId))
  );

  // Also sample accrued funding fees while open
  let accruedFunding = active.fundingFees ?? 0;
  try {
    const fundingRows = await binanceRequest<any[]>(
      'GET',
      '/fapi/v1/income',
      {
        symbol: active.symbol,
        incomeType: 'FUNDING_FEE',
        startTime: active.openedAt,
        limit: 50,
      },
      true,
      credentials
    );
    if (Array.isArray(fundingRows)) {
      const validRows = fundingRows.filter(
        (row: any) =>
          row?.symbol === active.symbol &&
          row?.incomeType === 'FUNDING_FEE' &&
          row?.asset === active.settlementAsset &&
          finiteExchangeNumber(row?.income) !== null
      );
      if (validRows.length === fundingRows.length) {
        accruedFunding = validRows.reduce((sum: number, row: any) => sum + Number(row.income), 0);
      }
    }
  } catch {
    // Non-fatal
  }

  if (!slAlive) {
    recordCriticalError(
      'MONITOR_MISSING_SL',
      `Protective STOP_MARKET Algo order missing for open ${active.symbol} position.`,
      active.symbol
    );
  }

  await updateOpenTradeMetrics(active.id, {
    markPrice: livePos.markPrice,
    entryPrice: livePos.entryPrice > 0 ? livePos.entryPrice : active.entryPrice,
    remainingPositionQuantity: String(Math.abs(livePos.positionAmt)),
    unrealizedPnl: livePos.unRealizedProfit,
    fundingFees: accruedFunding,
    stopStatus: slAlive ? 'ARMED' : 'FAILED',
    takeProfitStatus: tpAlive ? 'ARMED' : 'FAILED',
  });

  return {
    snapshot,
    activeTradeStillOpen: true,
    reconcileNote: `${active.symbol} OPEN · entry=$${livePos.entryPrice.toFixed(4)} mark=$${livePos.markPrice.toFixed(4)} uPnL=${livePos.unRealizedProfit >= 0 ? '+' : ''}$${livePos.unRealizedProfit.toFixed(2)}`,
  };
}

export function markUncertainStartupTrades(active: AgentTradeRecord | null): void {
  if (!active) return;
  appendAgentLog(
    'AGENT_6_MONITOR',
    'WARN',
    `Server restarted with OPEN trade ${active.symbol} (entry=${active.entryPrice}, SL Algo #${active.stopAlgoId}, TP Algo #${active.targetAlgoId}). Auto-trading remains DISABLED until explicit resumption; monitoring continues.`,
    active.symbol
  );
}
