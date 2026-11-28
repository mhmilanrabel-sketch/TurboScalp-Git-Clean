// server/agent/agent.test.ts
// Comprehensive Phase 8 verification suite across Agents 1-6:
// Discovery, Quant >= 65/100, Gemini schema & DEGRADED fallback,
// Mathematical Risk Manager, Execution Agent (partial fills, Hedge/One-Way Algo orders,
// rollback on SL/TP failure, duplicate/ambiguous order protection),
// Trade Monitor reconciliation, restart persistence, and paper-trading backtest.

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

const tempJournal = path.join(
  os.tmpdir(),
  `turboscalp-agent-suite-${Date.now()}-${Math.random().toString(36).slice(2)}.json`
);
const tempGeminiQuota = path.join(
  os.tmpdir(),
  `turboscalp-agent-gemini-${Date.now()}-${Math.random().toString(36).slice(2)}.json`
);
process.env.TURBOSCALP_AGENT_STORAGE_FILE = tempJournal;
process.env.TURBOSCALP_GEMINI_STATE_FILE = tempGeminiQuota;

import { filterClosedCandles, type RawKline } from '../quantRoutes.js';
import {
  buildProtectiveAlgoParams,
  executeApprovedOrder,
  extractFillMetrics,
  type BinanceRequestFn,
} from './executionManager.js';
import {
  clearGeminiAnalystCache,
  runGeminiMarketAnalysis,
  validateGeminiPayloadSchema,
} from './geminiAnalyst.js';
import { detectUnusualActivity } from './marketDiscovery.js';
import { analyzeMarketQuantitatively } from './quantAnalyst.js';
import {
  evaluateRisk,
  floorToStep,
  HARD_RISK_CONSTANTS,
  roundPriceToTick,
  type ExchangeSymbolFilter,
  type RiskEvaluationInput,
} from './riskManager.js';
import {
  ensureAgentStorageLoaded,
  getActiveTradeRecord,
  getCriticalErrors,
  getPerformanceSummary,
  getSymbolCooldown,
  getLearningSamples,
  recordTradeClosed,
  recordTradeOpened,
  recordManualTradeReconciliation,
  DEFAULT_AGENT_CONFIG,
  sanitizeConfig,
  notifyTelegramEvent,
  syncDailyEquity,
} from './agentStorage.js';
import {
  markUncertainStartupTrades,
  reconcilePositionAndOrders,
  verifyClosingFills,
  verifyEntryFills,
  resolveBotExitOrderIds,
  cancelRemainingProtectiveAlgosAfterFlat,
} from './tradeMonitor.js';

function makeCandles(
  count: number,
  intervalMs: number,
  startPrice: number,
  step: number,
  endMs: number,
  spikeLastVol = false
): RawKline[] {
  const out: RawKline[] = [];
  const startOpen = endMs - count * intervalMs;
  for (let i = 0; i < count; i++) {
    const openTime = startOpen + i * intervalMs;
    const closeTime = openTime + intervalMs - 1;
    const open = Math.max(1, startPrice + i * step);
    const close = Math.max(1, open + step * 0.92);
    const high = Math.max(open, close) + Math.abs(step) * 0.5 + 0.1;
    const low = Math.max(0.5, Math.min(open, close) - Math.abs(step) * 0.5 - 0.1);
    const isLast = i === count - 1;
    out.push({
      openTime,
      open,
      high,
      low,
      close: isLast ? close + (step >= 0 ? 1 : -1) * Math.abs(step) * 2.5 : close,
      volume: isLast && spikeLastVol ? 9000 : 1200 + (i % 4) * 50,
      closeTime,
    });
  }
  return out;
}

const BTC_FILTER: ExchangeSymbolFilter = {
  symbol: 'BTCUSDT',
  status: 'TRADING',
  contractType: 'PERPETUAL',
  quoteAsset: 'USDT',
  tickSize: 0.1,
  stepSize: 0.001,
  minQty: 0.001,
  maxQty: 1000,
  minNotional: 5,
};

function makeRiskInput(now = 1_750_000_000_000): RiskEvaluationInput {
  return {
    signal: {
      symbol: 'BTCUSDT',
      direction: 'BUY',
      heuristicScore: 80,
      signalStrengthScore: 80,
      trendStrength: 85,
      price: 50_000,
      stopLoss: 49_500, // riskPerUnit = $500 (1.0%)
      takeProfit: 50_900,
      atr14: 300,
      volatilityPct: 0.6,
      latestClosedCandleTime: now - 30_000,
      fetchedAt: now - 2_000,
    },
    aiAnalysis: {
      symbol: 'BTCUSDT',
      available: true,
      degraded: false,
      direction: 'BUY',
      marketRegime: 'TRENDING',
      confidence: 0.78,
      sentiment: 'BULLISH',
      riskFlags: [],
      reasoning: '15m trend and 5m momentum agree',
      analyzedAt: now - 1_000,
    },
    account: {
      connected: true,
      canTrade: true,
      orderTestPassed: true,
      availableBalance: 10_000, // riskAmount = $25; qty = 25/500 = 0.05 BTC ($2500 notional) -> capped at $100 notional = 0.002 BTC
      totalWalletBalance: 10_000,
      totalUnrealizedProfit: 0,
    },
    openPositions: [],
    openOrdersCount: 0,
    symbolFilter: BTC_FILTER,
    dailyEquity: {
      dateUtc: '2025-06-15',
      startingEquity: 10_000,
      realizedPnlToday: 0,
    },
    cooldownUntilMs: null,
    executionLocked: false,
    inFlightSymbols: new Set(),
    duplicateClientOrderExists: false,
    requireAiApproval: true,
    minSignalScore: 65,
    maxNotionalUsd: 100,
    maxLeverage: 2,
    proposedClientOrderId: 'TS_BTCUSDT_TEST1',
    nowMs: now,
  };
}

test('TEST 1: Closed candles only & unusual volume/volatility detection', () => {
  const now = 1_750_000_000_000;
  const raw = [
    [now - 900_000, '100', '103', '99', '102', '1200', now - 1],
    [now - 300_000, '102', '104', '101', '103', '1400', now],
    [now, '103', '105', '102', '104', '500', now + 299_000], // Unfinished
  ];
  const closed = filterClosedCandles(raw, now);
  assert.equal(closed.length, 2);
  assert.ok(closed.every((c) => c.closeTime <= now));

  const c15 = makeCandles(60, 15 * 60_000, 100, 0.5, now, true);
  const c5 = makeCandles(60, 5 * 60_000, 120, 0.2, now, true);
  const activity = detectUnusualActivity(c5, c15, 4.2);
  assert.equal(activity.unusualVolume, true);
  assert.equal(activity.unusualVolatility, true);
  assert.ok(activity.volumeSpikeRatio15m >= 1.6);
});

test('TEST 2: Quant Agent score >= 65 & Gemini schema validation + DEGRADED handling', async () => {
  const now = 1_750_000_000_000;
  const bull15 = makeCandles(80, 15 * 60_000, 100, 0.7, now, true);
  const bull5 = makeCandles(80, 5 * 60_000, 138, 0.23, now, true);
  const quant = analyzeMarketQuantitatively(
    {
      symbol: 'ETHUSDT',
      priceChangePercent: 4.5,
      quoteVolume: 150_000_000,
      candles5m: bull5,
      candles15m: bull15,
      unusualVolume: true,
      unusualVolatility: true,
      latestClosedCandleTime: bull5[bull5.length - 1].closeTime,
      fetchedAt: now,
    },
    65
  );

  assert.equal(quant.direction, 'BUY');
  assert.ok(quant.signalStrengthScore >= 65);
  assert.equal(quant.mtfAligned, true);

  // Valid Gemini JSON schema
  const valid = validateGeminiPayloadSchema(
    {
      symbol: 'ETHUSDT',
      direction: 'BUY',
      marketRegime: 'TRENDING',
      confidence: 0.81,
      sentiment: 'BULLISH',
      riskFlags: [],
      reasoning: '15m and 5m EMAs aligned upward',
    },
    'ETHUSDT'
  );
  assert.equal(valid.confidence, 0.81);
  assert.equal(valid.marketRegime, 'TRENDING');

  // Gemini throws 503 / unavailable -> retries then strictly reported as DEGRADED / OVERLOADED
  clearGeminiAnalystCache();
  const degradedRes = await runGeminiMarketAnalysis(quant, [], {
    bypassCache: true,
    retryDelaysMs: [1, 1],
    jitterFn: () => 0,
    minIntervalMs: 0,
    generateFn: async () => {
      throw new Error('503 Service Unavailable');
    },
  });
  assert.equal(degradedRes.available, false);
  assert.equal(degradedRes.degraded, true);
  assert.equal(degradedRes.direction, 'HOLD');
  assert.equal(degradedRes.errorCategory, 'CAPACITY_503');
  assert.ok(degradedRes.riskFlags.some((f) => /DEGRADED|OVERLOADED/i.test(f)));
});

test('TEST 3: Risk Manager mathematical formula, exchange step/tick rounding & every rejection rule', () => {
  const now = 1_750_000_000_000;
  // Exact sizing math without multiplying leverage into risk budget:
  // balance = 2000 -> riskAmount = 2000 * 0.0025 = $5.00
  // entry = 50_000, sl = 49_500 -> riskPerUnit = $500
  // math qty = 5 / 500 = 0.01 BTC -> notional $500 -> capped at MAX_ORDER_NOTIONAL $100 = 0.002 BTC
  const smallCapInput = makeRiskInput(now);
  smallCapInput.account.availableBalance = 2_000;
  const approved = evaluateRisk(smallCapInput);
  assert.equal(approved.approved, true);
  assert.equal(approved.orderPlan!.quantity, '0.002');
  assert.ok(approved.orderPlan!.notionalUsd <= HARD_RISK_CONSTANTS.MAX_ORDER_NOTIONAL_USD);
  assert.ok(approved.orderPlan!.riskPercentOfAvailable <= HARD_RISK_CONSTANTS.RISK_PER_TRADE_PCT);
  assert.equal(floorToStep(0.00299, 0.001), '0.002');
  assert.equal(roundPriceToTick(49500.14, 0.1), '49500.1');

  // When risk budget is smaller than $100 notional cap: balance = $10_000, sl distance = 5% ($2500/unit)
  // riskAmount = $25 -> qty = 25 / 2500 = 0.01 BTC? Wait 0.01*50000=$500 capped; try balance=$2000, sl=48000 ($2000/unit):
  // riskAmount = $5 -> qty = 5/2000 = 0.0025 -> step floored 0.002 -> risk = $4.00 (no leverage multiplication)
  const riskBounded = makeRiskInput(now);
  riskBounded.account.availableBalance = 2_000;
  riskBounded.signal.stopLoss = 48_000;
  riskBounded.signal.takeProfit = 53_000;
  const rbRes = evaluateRisk(riskBounded);
  assert.equal(rbRes.approved, true);
  assert.equal(rbRes.orderPlan!.quantity, '0.002');

  // All mandatory rejection conditions:
  const cases: Array<[string, (i: RiskEvaluationInput) => void]> = [
    ['disconnected', (i) => (i.account.connected = false)],
    ['permission disabled', (i) => (i.account.canTrade = false)],
    ['order test unconfirmed', (i) => (i.account.orderTestPassed = false)],
    ['stale data', (i) => (i.signal.fetchedAt = now - 120_000)],
    ['low score', (i) => (i.signal.signalStrengthScore = 60)],
    ['AI DEGRADED', (i) => { i.aiAnalysis!.available = false; i.aiAnalysis!.degraded = true; }],
    ['AI conflict', (i) => (i.aiAnalysis!.direction = 'SELL')],
    ['invalid stop-loss', (i) => (i.signal.stopLoss = i.signal.price + 100)],
    ['daily loss limit', (i) => (i.dailyEquity.realizedPnlToday = -105)],
    ['open position', (i) => (i.openPositions = [{ symbol: 'ETHUSDT', positionAmt: 0.1 }])],
    ['duplicate order', (i) => (i.duplicateClientOrderExists = true)],
    ['cooldown', (i) => (i.cooldownUntilMs = now + 600_000)],
  ];

  for (const [label, mutate] of cases) {
    const scenario = makeRiskInput(now);
    mutate(scenario);
    const out = evaluateRisk(scenario);
    assert.equal(out.approved, false, `Expected rejection for: ${label}`);
  }
});

test('Local Qwen remains advisory unless explicitly enabled in config and Risk Manager input', () => {
  assert.equal(DEFAULT_AGENT_CONFIG.localAiApprovalEnabled, false);
  assert.equal(sanitizeConfig({ localAiApprovalEnabled: true }).localAiApprovalEnabled, true);
  assert.equal(sanitizeConfig({ localAiApprovalEnabled: 1 as any }).localAiApprovalEnabled, false);

  const advisoryInput = makeRiskInput();
  advisoryInput.aiAnalysis!.provider = 'QWEN_LOCAL';
  const advisoryDecision = evaluateRisk(advisoryInput);
  assert.equal(advisoryDecision.approved, false);
  assert.match(
    advisoryDecision.checks.find((check) => check.name === 'AI Analyst Approval')?.detail || '',
    /advisory mode/i
  );

  const explicitlyEnabledInput = makeRiskInput();
  explicitlyEnabledInput.aiAnalysis!.provider = 'QWEN_LOCAL';
  explicitlyEnabledInput.allowLocalAiApproval = true;
  const enabledDecision = evaluateRisk(explicitlyEnabledInput);
  assert.equal(enabledDecision.approved, true);
});

test('TEST 4: Paper-trading closed-candle simulation enforces limits without exchange writes', () => {
  const now = 1_750_000_000_000;
  const full15 = makeCandles(110, 15 * 60_000, 100, 0.6, now, true);
  const full5 = makeCandles(330, 5 * 60_000, 100, 0.2, now, true);

  let executedSimTrades = 0;
  for (let i = 65; i <= 105; i += 10) {
    const win15 = full15.slice(0, i);
    const cutoff = win15[win15.length - 1].closeTime;
    const win5 = full5.filter((c) => c.closeTime <= cutoff).slice(-80);
    const sig = analyzeMarketQuantitatively(
      {
        symbol: 'BTCUSDT',
        priceChangePercent: 3.5,
        quoteVolume: 200_000_000,
        candles5m: win5,
        candles15m: win15,
        unusualVolume: true,
        unusualVolatility: false,
        latestClosedCandleTime: cutoff,
        fetchedAt: cutoff + 500,
      },
      65
    );
    const decision = evaluateRisk({
      signal: sig,
      aiAnalysis: {
        symbol: 'BTCUSDT',
        available: true,
        degraded: false,
        direction: sig.direction,
        marketRegime: 'TRENDING',
        confidence: 0.76,
        sentiment: sig.direction === 'BUY' ? 'BULLISH' : 'NEUTRAL',
        riskFlags: [],
        reasoning: 'Paper simulation alignment',
        analyzedAt: cutoff + 600,
      },
      account: {
        connected: true,
        canTrade: true,
        orderTestPassed: true,
        availableBalance: 2500,
        totalWalletBalance: 2500,
        totalUnrealizedProfit: 0,
      },
      openPositions: [],
      openOrdersCount: 0,
      symbolFilter: BTC_FILTER,
      dailyEquity: {
        dateUtc: '2025-06-15',
        startingEquity: 2500,
        realizedPnlToday: 0,
      },
      cooldownUntilMs: null,
      executionLocked: false,
      inFlightSymbols: new Set(),
      requireAiApproval: true,
      nowMs: cutoff + 1000,
    });
    if (decision.approved) executedSimTrades++;
  }
  assert.ok(executedSimTrades >= 1);
});

test('TEST 5 & 6: Execution Agent Hedge/One-Way Algo Exits, Partial Fill, Ambiguous Entry Recovery & SL Failure Rollback', async () => {
  await ensureAgentStorageLoaded();

  // Verify Hedge Mode Algo parameters adhere strictly to Binance rules (no quantity/reduceOnly when closePosition=true, triggerPrice used)
  const hedgeStop = buildProtectiveAlgoParams({
    symbol: 'BTCUSDT',
    entrySide: 'BUY',
    positionMode: 'HEDGE',
    positionSide: 'LONG',
    type: 'STOP_MARKET',
    triggerPrice: '49500.0',
    clientAlgoId: 'SL_1',
  });
  assert.equal(hedgeStop.algoType, 'CONDITIONAL');
  assert.equal(hedgeStop.side, 'SELL');
  assert.equal(hedgeStop.positionSide, 'LONG');
  assert.equal(hedgeStop.triggerPrice, '49500.0');
  assert.equal(hedgeStop.workingType, 'MARK_PRICE');
  assert.equal(hedgeStop.closePosition, 'true');
  assert.equal((hedgeStop as any).quantity, undefined);
  assert.equal((hedgeStop as any).reduceOnly, undefined);
  assert.equal((hedgeStop as any).stopPrice, undefined);

  const fill = extractFillMetrics(
    { orderId: 901, status: 'PARTIALLY_FILLED', executedQty: '0.001', avgPrice: '50010.0' },
    50_000
  );
  assert.equal(fill.executedQty, 0.001);
  assert.equal(fill.avgPrice, 50_010);

  // Rollback test: SL succeeds, TP fails -> preserve SL, attempt MARKET close, keep recovery locked, pause engine, record CRITICAL error
  const decision = evaluateRisk(makeRiskInput());
  assert.equal(decision.approved, true);

  let canceledAlgo = false;
  let marketCloseCalled = false;
  let pausedCalled = false;

  const mockBinance = (async (method: string, endpoint: string, params?: Record<string, any>): Promise<any> => {
    if (endpoint === '/fapi/v1/positionSide/dual') return { dualSidePosition: false };
    if (endpoint === '/fapi/v1/leverage') return { leverage: 1 };
    if (method === 'POST' && endpoint === '/fapi/v1/order' && params?.side === 'BUY') {
      return { orderId: 555, status: 'FILLED', executedQty: '0.002', avgPrice: '50000' };
    }
    if (method === 'POST' && endpoint === '/fapi/v1/algoOrder' && params?.type === 'STOP_MARKET') {
      return { algoId: 777, clientAlgoId: params.clientAlgoId };
    }
    if (method === 'POST' && endpoint === '/fapi/v1/algoOrder' && params?.type === 'TAKE_PROFIT_MARKET') {
      throw new Error('Binance Demo -2021 Order would immediately trigger');
    }
    if (method === 'DELETE' && endpoint === '/fapi/v1/algoOrder') {
      canceledAlgo = true;
      return { success: true };
    }
    if (method === 'POST' && endpoint === '/fapi/v1/order' && params?.side === 'SELL') {
      marketCloseCalled = true;
      return { orderId: 556, status: 'FILLED', executedQty: '0.002' };
    }
    if (method === 'GET' && endpoint === '/fapi/v3/positionRisk') {
      return [{ symbol: 'BTCUSDT', positionAmt: '0' }];
    }
    return {};
  }) as BinanceRequestFn;

  const quantMock = analyzeMarketQuantitatively(
    {
      symbol: 'BTCUSDT',
      priceChangePercent: 3.1,
      quoteVolume: 200_000_000,
      candles5m: makeCandles(70, 5 * 60_000, 100, 0.25, 1_750_000_000_000, true),
      candles15m: makeCandles(70, 15 * 60_000, 100, 0.75, 1_750_000_000_000, true),
      unusualVolume: true,
      unusualVolatility: false,
      latestClosedCandleTime: 1_749_999_999_999,
      fetchedAt: 1_750_000_000_000,
    },
    65
  );

  const rollbackOutcome = await executeApprovedOrder(
    decision,
    quantMock,
    makeRiskInput().aiAnalysis!,
    BTC_FILTER,
    {
      credentials: { apiKey: 'demo-key', apiSecret: 'demo-secret' },
      binanceRequest: mockBinance,
      inFlightSymbols: new Set(),
      onPauseRequired: () => {
        pausedCalled = true;
      },
    }
  );

  assert.equal(rollbackOutcome.success, false);
  assert.equal(canceledAlgo, false); // Protective Algo cancellation is prohibited in rollback
  assert.equal(marketCloseCalled, true);
  assert.equal(pausedCalled, true);
  assert.equal(rollbackOutcome.tradeRecord?.executionStatus, 'UNCERTAIN_RECOVERY_NEEDED');
  assert.equal(getActiveTradeRecord()?.id, rollbackOutcome.tradeRecord?.id);
  assert.equal(rollbackOutcome.tradeRecord?.financialsVerified, false);
  assert.equal(rollbackOutcome.tradeRecord?.realizedPnl, null);
  assert.equal(rollbackOutcome.tradeRecord?.netPnl, null);
  assert.equal(
    getLearningSamples(20).some(
      (sample) => sample.tradeId === rollbackOutcome.tradeRecord?.id
    ),
    false
  );
  assert.ok(getCriticalErrors().length >= 1);

  // Verify duplicate clientOrderId is blocked after rollback recorded it
  const dupBlocked = await executeApprovedOrder(
    decision,
    quantMock,
    makeRiskInput().aiAnalysis!,
    BTC_FILTER,
    {
      credentials: { apiKey: 'demo-key', apiSecret: 'demo-secret' },
      binanceRequest: mockBinance,
      inFlightSymbols: new Set(),
      onPauseRequired: () => {},
    }
  );
  assert.equal(dupBlocked.success, false);
  assert.match(dupBlocked.error || '', /Duplicate execution blocked/i);
});

test('TEST 7 & 8: Successful Demo Entry + Protective Algo Verify + Monitor Closure + Cooldown + Non-blocking Telegram', async () => {
  await ensureAgentStorageLoaded();
  syncDailyEquity(10_000);

  const freshInput = makeRiskInput();
  freshInput.proposedClientOrderId = 'TS_BTCUSDT_TEST7';
  const decision = evaluateRisk(freshInput);
  assert.equal(decision.approved, true);

  let positionOpenOnExchange = true;
  let canceledCount = 0;

  const mockExchange = (async (method: string, endpoint: string, params?: Record<string, any>): Promise<any> => {
    if (endpoint === '/fapi/v1/positionSide/dual') return { dualSidePosition: true };
    if (endpoint === '/fapi/v1/leverage') return { leverage: 1 };
    if (method === 'GET' && endpoint === '/fapi/v1/order') {
      return {
        symbol: 'BTCUSDT', orderId: Number(params?.orderId), clientOrderId: 'algo-child-3002',
        side: 'SELL', positionSide: 'LONG', status: 'FILLED', executedQty: '0.002',
      };
    }
    if (method === 'POST' && endpoint === '/fapi/v1/order') {
      return { orderId: 1001, status: 'FILLED', executedQty: '0.002', avgPrice: '50000' };
    }
    if (method === 'POST' && endpoint === '/fapi/v1/algoOrder') {
      return {
        algoId: params?.type === 'STOP_MARKET' ? 2001 : 2002,
        clientAlgoId: params?.clientAlgoId,
      };
    }
    if (method === 'GET' && endpoint === '/fapi/v1/openAlgoOrders') {
      return positionOpenOnExchange
        ? [
            { symbol: 'BTCUSDT', algoId: 2001, clientAlgoId: params?.clientAlgoId || '' },
            { symbol: 'BTCUSDT', algoId: 2002, clientAlgoId: params?.clientAlgoId || '' },
          ]
        : [];
    }
    if (endpoint === '/fapi/v3/account') {
      return {
        totalWalletBalance: '10001.70',
        availableBalance: '10001.70',
        totalUnrealizedProfit: '0',
      };
    }
    if (endpoint === '/fapi/v1/accountConfig') {
      return {
        canTrade: true,
        canDeposit: true,
        canWithdraw: true,
        dualSidePosition: true,
        multiAssetsMargin: false,
        feeTier: 0,
      };
    }
    if (endpoint === '/fapi/v3/positionRisk') {
      return positionOpenOnExchange
        ? [
            {
              symbol: 'BTCUSDT',
              positionSide: 'LONG',
              positionAmt: '0.002',
              entryPrice: '50000',
              markPrice: '50400',
              unRealizedProfit: '0.80',
              leverage: '1',
            },
          ]
        : [];
    }
    if (endpoint === '/fapi/v1/openOrders') return [];
    if (method === 'GET' && endpoint === '/fapi/v1/algoOrder') {
      const isStop = String(params?.algoId) === '2001';
      return {
        symbol: 'BTCUSDT',
        algoId: isStop ? 2001 : 2002,
        clientAlgoId: isStop ? recordedClientAlgoIds[0] : recordedClientAlgoIds[1],
        side: 'SELL',
        positionSide: 'LONG',
        algoStatus: isStop ? 'CANCELED' : 'TRIGGERED',
        actualOrderId: isStop ? '' : '3002',
      };
    }
    if (endpoint === '/fapi/v1/income') {
      return [];
    }
    if (endpoint === '/fapi/v1/userTrades') {
      if (String(params?.orderId) === '1001') {
        return [{
          symbol: 'BTCUSDT',
          id: 90000,
          orderId: 1001,
          side: 'BUY',
          positionSide: 'LONG',
          qty: '0.002',
          price: '50000',
          realizedPnl: '0',
          commission: '0.04',
          commissionAsset: 'USDT',
          marginAsset: 'USDT',
          time: Date.now(),
        }];
      }
      return [{
        symbol: 'BTCUSDT',
        id: 90001,
        orderId: '3002',
        side: 'SELL',
        positionSide: 'LONG',
        qty: '0.002',
        price: '50900',
        realizedPnl: '1.80',
        commission: '0.08',
        commissionAsset: 'USDT',
        marginAsset: 'USDT',
        time: Date.now(),
      }];
    }
    if (method === 'DELETE' && endpoint === '/fapi/v1/algoOrder') {
      canceledCount++;
      return { success: true };
    }
    return {};
  }) as BinanceRequestFn;

  // Customize openAlgoOrders mock to return exact clientAlgoIds created by executionManager
  const recordedClientAlgoIds: string[] = [];
  const wrappedExchange = (async (method: any, endpoint: string, params?: Record<string, any>, signed?: boolean, creds?: any): Promise<any> => {
    if (method === 'POST' && endpoint === '/fapi/v1/algoOrder' && params?.clientAlgoId) {
      recordedClientAlgoIds.push(params.clientAlgoId);
    }
    if (method === 'GET' && endpoint === '/fapi/v1/openAlgoOrders') {
      return recordedClientAlgoIds.map((id, idx) => ({
        symbol: 'BTCUSDT',
        algoId: 2001 + idx,
        clientAlgoId: id,
      }));
    }
    return mockExchange(method, endpoint, params, signed, creds);
  }) as BinanceRequestFn;

  const quantMock = analyzeMarketQuantitatively(
    {
      symbol: 'BTCUSDT',
      priceChangePercent: 3.1,
      quoteVolume: 200_000_000,
      candles5m: makeCandles(70, 5 * 60_000, 100, 0.25, 1_750_000_000_000, true),
      candles15m: makeCandles(70, 15 * 60_000, 100, 0.75, 1_750_000_000_000, true),
      unusualVolume: true,
      unusualVolatility: false,
      latestClosedCandleTime: 1_749_999_999_999,
      fetchedAt: 1_750_000_000_000,
    },
    65
  );

  const execRes = await executeApprovedOrder(
    decision,
    quantMock,
    makeRiskInput().aiAnalysis!,
    BTC_FILTER,
    {
      credentials: { apiKey: 'demo-key', apiSecret: 'demo-secret' },
      binanceRequest: wrappedExchange,
      inFlightSymbols: new Set(),
      onPauseRequired: () => {},
    }
  );
  assert.equal(execRes.success, true);
  assert.equal(execRes.tradeRecord?.positionMode, 'HEDGE');
  assert.equal(execRes.tradeRecord?.positionSide, 'LONG');
  assert.equal(execRes.tradeRecord?.stopStatus, 'ARMED');
  assert.equal(execRes.tradeRecord?.takeProfitStatus, 'ARMED');
  assert.ok(getActiveTradeRecord() !== null);

  // Pure reconciliation checks: only exact order/side/position/quantity/assets qualify.
  const exactFill = {
    symbol: 'BTCUSDT',
    id: 90001,
    orderId: '3002',
    side: 'SELL',
    positionSide: 'LONG',
    qty: '0.002',
    price: '50900',
    realizedPnl: '1.80',
    commission: '0.08',
    commissionAsset: 'USDT',
    marginAsset: 'USDT',
    time: Date.now(),
  };
  const exactEntryFill = {
    ...exactFill,
    id: 90000,
    orderId: String(execRes.tradeRecord!.entryOrderId),
    side: 'BUY',
    positionSide: 'LONG',
    qty: '0.002',
    price: '50000',
    realizedPnl: '0',
    commission: '0.04',
    time: execRes.tradeRecord!.openedAt - 1000,
  };
  assert.equal(verifyEntryFills(execRes.tradeRecord!, [exactEntryFill], Date.now() + 1000), 0.04);
  assert.equal(execRes.tradeRecord!.entryExecutedQuantity, '0.002');
  assert.equal(execRes.tradeRecord!.remainingPositionQuantity, '0.002');

  // Regression: a partially reduced live position must not overwrite original entry size.
  // The split fills below represent one prior bot-owned partial exit and the final exit.
  const partiallyReducedRecord = {
    ...execRes.tradeRecord!,
    executedQuantity: '0.001',
    entryExecutedQuantity: '0.002',
    remainingPositionQuantity: '0.001',
  };
  const splitEntryFills = [
    { ...exactEntryFill, id: 90010, qty: '0.001', commission: '0.02' },
    { ...exactEntryFill, id: 90011, qty: '0.001', commission: '0.02' },
  ];
  assert.equal(
    verifyEntryFills(partiallyReducedRecord, splitEntryFills, Date.now() + 1000),
    0.04
  );
  const splitExitFills = [
    { ...exactFill, id: 90020, orderId: '3002', qty: '0.001', realizedPnl: '0.9', commission: '0.04' },
    { ...exactFill, id: 90021, orderId: '3003', qty: '0.001', realizedPnl: '0.9', commission: '0.04' },
  ];
  const splitClose = verifyClosingFills(
    partiallyReducedRecord,
    ['3002', '3003'],
    { '3002': 0.001, '3003': 0.001 },
    splitExitFills,
    [],
    Date.now() + 1000
  );
  assert.equal(splitClose.realizedPnl, 1.8);
  assert.equal(splitClose.tradingFees, 0.08);

  // Legacy records without an immutable original quantity fail closed for automatic verification.
  assert.throws(
    () => verifyEntryFills(
      { ...execRes.tradeRecord!, entryExecutedQuantity: undefined },
      [exactEntryFill],
      Date.now() + 1000
    ),
    /immutable original entry quantity/i
  );
  assert.throws(
    () => verifyClosingFills(
      { ...execRes.tradeRecord!, entryExecutedQuantity: undefined },
      ['3002'],
      { '3002': 0.002 },
      [exactFill],
      [],
      Date.now() + 1000
    ),
    /immutable original entry quantity/i
  );
  assert.throws(
    () => verifyEntryFills(execRes.tradeRecord!, [{ ...exactEntryFill, side: 'SELL' }], Date.now() + 1000),
    /entry fill side mismatch/i
  );
  assert.throws(
    () => verifyEntryFills(execRes.tradeRecord!, [{ ...exactEntryFill, qty: '0.001' }], Date.now() + 1000),
    /entry fill quantity mismatch/i
  );
  const verifiedExact = verifyClosingFills(
    execRes.tradeRecord!, ['3002'], { '3002': 0.002 }, [exactFill], [], Date.now() + 1000
  );
  assert.equal(verifiedExact.realizedPnl, 1.8);
  assert.equal(verifiedExact.tradingFees, 0.08);
  assert.equal(verifiedExact.exitPrice, 50900);
  const splitCloseFills = [
    { ...exactFill, id: 90001, orderId: '3002', qty: '0.0015' },
    { ...exactFill, id: 90002, orderId: '3003', qty: '0.0005' },
  ];
  assert.throws(
    () => verifyClosingFills(
      execRes.tradeRecord!, ['3002', '3003'], { '3002': 0.001, '3003': 0.001 },
      splitCloseFills, [], Date.now() + 1000
    ),
    /per-order executed quantity mismatch/i
  );
  assert.throws(
    () => verifyClosingFills(execRes.tradeRecord!, ['3002'], { '3002': 0.002 }, [{ ...exactFill, orderId: '9999' }], [], Date.now() + 1000),
    /exact closing order IDs/i
  );
  assert.throws(
    () => verifyClosingFills(execRes.tradeRecord!, ['3002'], { '3002': 0.002 }, [{ ...exactFill, side: 'BUY' }], [], Date.now() + 1000),
    /side mismatch/i
  );
  assert.throws(
    () => verifyClosingFills(execRes.tradeRecord!, ['3002'], { '3002': 0.002 }, [{ ...exactFill, qty: '0.001' }], [], Date.now() + 1000),
    /quantity mismatch/i
  );
  assert.throws(
    () => verifyClosingFills(execRes.tradeRecord!, ['3002'], { '3002': 0.002 }, [exactFill], [{ symbol: 'BTCUSDT', incomeType: 'FUNDING_FEE', income: '-0.02', asset: 'USDT', time: Date.now() }], Date.now() + 1000),
    /cannot be uniquely attributed/i
  );
  assert.throws(
    () => verifyClosingFills(execRes.tradeRecord!, ['3002'], { '3002': 0.002 }, [{ ...exactFill, commissionAsset: 'BNB' }], [], Date.now() + 1000),
    /asset does not match/i
  );
  await assert.rejects(
    () => resolveBotExitOrderIds(
      execRes.tradeRecord!,
      (async (_method: any, _endpoint: any, params?: Record<string, any>) => ({
        symbol: 'BTCUSDT',
        algoId: params?.algoId,
        clientAlgoId: params?.clientAlgoId,
        algoStatus: 'NEW',
      })) as BinanceRequestFn,
      { apiKey: 'demo-key', apiSecret: 'demo-secret' }
    ),
    /remains active or unresolved/i
  );

  // A terminal emergency order with zero fills is verified but excluded;
  // the triggered Algo child order must independently close the full quantity.
  const zeroFillEmergencyTrade = {
    ...execRes.tradeRecord!,
    emergencyOrderId: 8801,
    emergencyClientOrderId: 'EMG_ZERO_FILL_TEST',
    exitOrderIds: [],
  };
  const zeroFillResolution = await resolveBotExitOrderIds(
    zeroFillEmergencyTrade,
    (async (method: any, endpoint: any, params?: Record<string, any>) => {
      if (method === 'GET' && endpoint === '/fapi/v1/order') {
        if (String(params?.orderId) === '8801') {
          return {
            symbol: 'BTCUSDT', orderId: 8801, clientOrderId: 'EMG_ZERO_FILL_TEST',
            side: 'SELL', positionSide: 'LONG', status: 'CANCELED', executedQty: '0',
          };
        }
        return {
          symbol: 'BTCUSDT', orderId: 3002, clientOrderId: 'algo-child-3002',
          side: 'SELL', positionSide: 'LONG', status: 'FILLED', executedQty: '0.002',
        };
      }
      if (method === 'GET' && endpoint === '/fapi/v1/algoOrder') {
        const isStop = String(params?.algoId) === '2001';
        return {
          symbol: 'BTCUSDT', algoId: isStop ? 2001 : 2002,
          clientAlgoId: isStop ? recordedClientAlgoIds[0] : recordedClientAlgoIds[1],
          algoStatus: isStop ? 'CANCELED' : 'TRIGGERED',
          actualOrderId: isStop ? '' : '3002',
        };
      }
      throw new Error(`Unexpected mock request ${method} ${endpoint}`);
    }) as BinanceRequestFn,
    { apiKey: 'demo-key', apiSecret: 'demo-secret' }
  );
  assert.deepEqual(zeroFillResolution.orderIds, ['3002']);
  assert.equal(zeroFillResolution.executedQtyByOrderId['3002'], 0.002);

  // A zero-fill emergency order that remains NEW is not terminal and keeps recovery locked.
  await assert.rejects(
    () => resolveBotExitOrderIds(
      { ...zeroFillEmergencyTrade, emergencyOrderId: 8802, emergencyClientOrderId: 'EMG_NEW_TEST' },
      (async (_method: any, _endpoint: any, params?: Record<string, any>) => ({
        symbol: 'BTCUSDT', orderId: 8802, clientOrderId: 'EMG_NEW_TEST',
        side: 'SELL', positionSide: 'LONG', status: 'NEW', executedQty: '0',
      })) as BinanceRequestFn,
      { apiKey: 'demo-key', apiSecret: 'demo-secret' }
    ),
    /remains non-terminal/i
  );

  // After a fresh exchange-flat snapshot, cancel only a still-NEW bot-owned Algo.
  // A sibling Algo that already triggered is left for exact child-order reconciliation.
  const algoFlatCleanupStates: Record<string, string> = { '2001': 'NEW', '2002': 'TRIGGERED' };
  const algoFlatCleanupDeletes: string[] = [];
  await cancelRemainingProtectiveAlgosAfterFlat(
    execRes.tradeRecord!,
    (async (method: any, endpoint: any, params?: Record<string, any>) => {
      const id = String(params?.algoId);
      if (endpoint !== '/fapi/v1/algoOrder') throw new Error(`Unexpected cleanup request ${method} ${endpoint}`);
      if (method === 'GET') {
        return {
          symbol: 'BTCUSDT', algoId: Number(id),
          clientAlgoId: id === '2001' ? recordedClientAlgoIds[0] : recordedClientAlgoIds[1],
          side: 'SELL', positionSide: 'LONG', algoStatus: algoFlatCleanupStates[id],
          actualOrderId: id === '2002' ? '3002' : '',
        };
      }
      if (method === 'DELETE') {
        algoFlatCleanupDeletes.push(id);
        algoFlatCleanupStates[id] = 'CANCELED';
        return { algoId: Number(id), code: '200', msg: 'success' };
      }
      throw new Error(`Unexpected cleanup method ${method}`);
    }) as BinanceRequestFn,
    { apiKey: 'demo-key', apiSecret: 'demo-secret' }
  );
  assert.deepEqual(algoFlatCleanupDeletes, ['2001']);
  assert.equal(algoFlatCleanupStates['2001'], 'CANCELED');
  assert.equal(algoFlatCleanupStates['2002'], 'TRIGGERED');
  assert.equal(execRes.tradeRecord!.stopStatus, 'CANCELLED');
  assert.equal(execRes.tradeRecord!.stopAlgoExchangeStatus, 'CANCELED');
  assert.equal(execRes.tradeRecord!.takeProfitStatus, 'TRIGGERED');
  assert.equal(execRes.tradeRecord!.takeProfitAlgoExchangeStatus, 'TRIGGERED');

  // Reset the stop journal fields to represent a separate cancellation-failure scenario.
  execRes.tradeRecord!.stopStatus = 'ARMED';
  delete execRes.tradeRecord!.stopAlgoExchangeStatus;

  // A failed cancel is not treated as success while the exact Algo still reports NEW.
  let cancelFailureQueries = 0;
  await assert.rejects(
    () => cancelRemainingProtectiveAlgosAfterFlat(
      execRes.tradeRecord!,
      (async (method: any, endpoint: any, params?: Record<string, any>) => {
        if (endpoint !== '/fapi/v1/algoOrder') throw new Error(`Unexpected request ${method} ${endpoint}`);
        if (method === 'DELETE') throw new Error('simulated cancel failure');
        cancelFailureQueries++;
        const id = String(params?.algoId);
        return {
          symbol: 'BTCUSDT', algoId: Number(id),
          clientAlgoId: id === '2001' ? recordedClientAlgoIds[0] : recordedClientAlgoIds[1],
          side: 'SELL', positionSide: 'LONG', algoStatus: 'NEW', actualOrderId: '',
        };
      }) as BinanceRequestFn,
      { apiKey: 'demo-key', apiSecret: 'demo-secret' }
    ),
    /still NEW after individual cancellation/i
  );
  assert.equal(cancelFailureQueries, 2);
  assert.equal(execRes.tradeRecord!.stopStatus, 'ARMED');
  assert.equal(execRes.tradeRecord!.stopAlgoExchangeStatus, 'NEW');

  // If DELETE races with a trigger, accept only a fresh query proving the exact
  // Algo is TRIGGERED with an actual child order; later code must verify that child.
  let racedAlgoQueries = 0;
  await cancelRemainingProtectiveAlgosAfterFlat(
    execRes.tradeRecord!,
    (async (method: any, endpoint: any, params?: Record<string, any>) => {
      if (endpoint !== '/fapi/v1/algoOrder') throw new Error(`Unexpected request ${method} ${endpoint}`);
      const id = String(params?.algoId);
      if (method === 'DELETE') throw new Error('simulated trigger/cancel race');
      racedAlgoQueries++;
      return {
        symbol: 'BTCUSDT', algoId: Number(id),
        clientAlgoId: id === '2001' ? recordedClientAlgoIds[0] : recordedClientAlgoIds[1],
        side: 'SELL', positionSide: 'LONG',
        algoStatus: id === '2001' && racedAlgoQueries === 1 ? 'NEW' : (id === '2001' ? 'TRIGGERED' : 'TRIGGERED'),
        actualOrderId: id === '2001' && racedAlgoQueries === 1 ? '' : '3002',
      };
    }) as BinanceRequestFn,
    { apiKey: 'demo-key', apiSecret: 'demo-secret' }
  );
  assert.equal(execRes.tradeRecord!.stopStatus, 'TRIGGERED');
  assert.equal(execRes.tradeRecord!.stopAlgoExchangeStatus, 'TRIGGERED');

  // Binance can age out canceled/expired no-fill Algo history; never infer its terminal state.
  await assert.rejects(
    () => resolveBotExitOrderIds(
      execRes.tradeRecord!,
      (async () => { throw new Error('Order does not exist'); }) as BinanceRequestFn,
      { apiKey: 'demo-key', apiSecret: 'demo-secret' }
    ),
    /manual evidence-based recovery workflow/i
  );

  // Reconcile while open
  markUncertainStartupTrades(getActiveTradeRecord());
  const whileOpen = await reconcilePositionAndOrders(
    wrappedExchange,
    { apiKey: 'demo-key', apiSecret: 'demo-secret' },
    30
  );
  assert.equal(whileOpen.activeTradeStillOpen, true);
  assert.equal(execRes.tradeRecord?.executedQuantity, '0.002');
  assert.equal(execRes.tradeRecord?.entryExecutedQuantity, '0.002');
  assert.equal(execRes.tradeRecord?.remainingPositionQuantity, '0.002');

  // Now simulate TP fill on exchange -> position becomes flat
  positionOpenOnExchange = false;
  const afterClose = await reconcilePositionAndOrders(
    wrappedExchange,
    { apiKey: 'demo-key', apiSecret: 'demo-secret' },
    30
  );
  assert.equal(afterClose.activeTradeStillOpen, false);
  assert.equal(canceledCount, 0); // Reconciliation must never cancel protective algo orders
  assert.ok(getSymbolCooldown('BTCUSDT') !== null); // 30m cooldown active

  const perf = getPerformanceSummary(10_001.7);
  assert.equal(perf.wins, 1);
  const verifiedSample = getLearningSamples(10).find(
    (sample) => sample.tradeId === execRes.tradeRecord?.id
  );
  assert.equal(verifiedSample?.financialsVerified, true);
  assert.equal(verifiedSample?.netPnl, 1.68);

  // A repeated close for an already-finalized trade must not change PnL or add a sample.
  const samplesBeforeDuplicateClose = getLearningSamples(10).length;
  const closedAtBeforeDuplicateClose = execRes.tradeRecord?.closedAt;
  await recordTradeClosed(execRes.tradeRecord!.id, {
    status: 'CLOSED',
    exitPrice: 50900,
    realizedPnl: 999,
    tradingFees: 0,
    fundingFees: 0,
    closeReason: 'DUPLICATE_CLOSE_REGRESSION_TEST',
    executionStatus: 'CLOSED',
    financialsVerified: true,
  });
  assert.equal(getLearningSamples(10).length, samplesBeforeDuplicateClose);
  assert.equal(execRes.tradeRecord?.closedAt, closedAtBeforeDuplicateClose);
  assert.equal(execRes.tradeRecord?.netPnl, 1.68);

  assert.equal(perf.totalTradingFees, 0.12);
  assert.equal(perf.totalFundingFees, 0);
  assert.equal(perf.netRealizedPnl, 1.68);

  // Manual recovery is permitted only with a complete operator attestation and separate evidence references.
  // It is an internal storage primitive, not an unauthenticated HTTP action.
  const manualRecoveryTrade = {
    ...execRes.tradeRecord!,
    id: `${execRes.tradeRecord!.id}-manual-recovery-test`,
    status: 'EMERGENCY_CLOSED' as const,
    executionStatus: 'UNCERTAIN_RECOVERY_NEEDED' as const,
    emergencyOrderId: 8803,
    emergencyClientOrderId: 'EMG_MANUAL_RECOVERY_TEST',
    exitOrderIds: [],
    financialsVerified: false,
    realizedPnl: null,
    netPnl: null,
    closedAt: Date.now(),
    closeReason: 'CRITICAL_OPEN_EXPOSURE: manual recovery regression test',
    manualReconciliation: undefined,
  };
  await recordTradeOpened(manualRecoveryTrade);
  const previousManualRecoveryToken = process.env.TURBOSCALP_MANUAL_RECOVERY_TOKEN;
  const manualRecoveryTestToken = 'test-only-manual-recovery-token-32chars-minimum';
  process.env.TURBOSCALP_MANUAL_RECOVERY_TOKEN = manualRecoveryTestToken;
  const manualEvidence = {
    confirmation: 'MANUAL_BINANCE_RECONCILIATION_CONFIRMED',
    authorizationToken: manualRecoveryTestToken,
    reviewedBy: 'test-reviewer',
    evidenceReferences: ['binance-order-export-test.csv', 'binance-trade-and-funding-export-test.csv'],
    entryOrderId: String(manualRecoveryTrade.entryOrderId),
    closingOrderIds: ['3002'],
    entryFillCount: 1,
    closingFillCount: 1,
    entryQuantity: 0.002,
    closingQuantity: 0.002,
    entryCommission: 0.04,
    entryCommissionAsset: 'USDT',
    exitCommission: 0.08,
    exitCommissionAsset: 'USDT',
    realizedPnl: 1.8,
    realizedPnlAsset: 'USDT',
    fundingFees: -0.02,
    fundingAsset: 'USDT',
    exitPrice: 50900,
    settlementAsset: 'USDT',
    exchangePositionFlat: true,
    protectiveOrdersTerminal: true,
    entryFillsVerified: true,
    closingFillsVerified: true,
    fundingAttributionVerified: true,
    noUnmatchedOrders: true,
    reviewNote: 'Regression test verifies manually reviewed exchange exports and terminal protective orders.',
  };
  await assert.rejects(
    () => recordManualTradeReconciliation(manualRecoveryTrade.id, {
      ...manualEvidence, protectiveOrdersTerminal: false,
    }),
    /all manual evidence confirmations must be true/i
  );
  assert.equal(getActiveTradeRecord()?.id, manualRecoveryTrade.id);
  await assert.rejects(
    () => recordManualTradeReconciliation(manualRecoveryTrade.id, {
      ...manualEvidence, authorizationToken: 'incorrect-test-token',
    }),
    /authorization token is missing, invalid, or not configured/i
  );
  await assert.rejects(
    () => recordManualTradeReconciliation(manualRecoveryTrade.id, {
      ...manualEvidence, exitCommissionAsset: 'BNB',
    }),
    /every manual financial component asset must match/i
  );
  const manuallyRecovered = await recordManualTradeReconciliation(
    manualRecoveryTrade.id, manualEvidence
  );
  assert.equal(manuallyRecovered.status, 'CLOSED');
  assert.equal(manuallyRecovered.executionStatus, 'CLOSED');
  assert.equal(manuallyRecovered.financialsVerified, true);
  assert.equal(manuallyRecovered.netPnl, 1.66);
  assert.ok(manuallyRecovered.manualReconciliation?.evidenceReferences.length === 2);
  assert.equal(
    getLearningSamples(20).some((sample) => sample.tradeId === manualRecoveryTrade.id),
    false
  );
  assert.notEqual(getActiveTradeRecord()?.id, manualRecoveryTrade.id);
  assert.ok(getSymbolCooldown('BTCUSDT') !== null);
  if (previousManualRecoveryToken === undefined) {
    delete process.env.TURBOSCALP_MANUAL_RECOVERY_TOKEN;
  } else {
    process.env.TURBOSCALP_MANUAL_RECOVERY_TOKEN = previousManualRecoveryToken;
  }
  await assert.rejects(
    () => recordManualTradeReconciliation(manualRecoveryTrade.id, manualEvidence),
    /only for an unresolved recovery trade/i
  );

  // Telegram gracefully no-ops when token/chatId are unset
  const tgOk = await notifyTelegramEvent('POSITION_CLOSED', 'Test message');
  assert.equal(tgOk, false);
});

test.after(async () => {
  await Promise.all([
    fs.rm(tempJournal, { force: true }).catch(() => {}),
    fs.rm(tempGeminiQuota, { force: true }).catch(() => {}),
  ]);
});
