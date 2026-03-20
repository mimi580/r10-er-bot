"""
R_10 EXPIRYRANGE BOT — SETTINGS
"""
import os

DERIV_APP_ID    = "1089"
DERIV_API_TOKEN = os.environ.get("DERIV_API_TOKEN", "")
DERIV_WS_URL    = "wss://ws.derivws.com/websockets/v3"

SYMBOL          = "R_10"
BARRIER         = 1.0
EXPIRY_MINUTES  = 2
EXPIRY_UNIT     = "m"

TICK_BUFFER     = 500
WARMUP_TICKS    = 120

# Model A: Normal dist
NORMAL_WINDOW           = 120
NORMAL_DF               = 5
NORMAL_PROB_MIN         = 0.50
NORMAL_STANDALONE_MIN   = 0.72
NORMAL_STANDALONE_FIX   = True

# Model B: Oscillation (Bollinger vars reused for window sizes)
BOLL_WINDOW     = 80
BOLL_BASELINE   = 200
BOLL_COMPRESS   = 0.55   # unused in new logic but kept for compat
BOLL_VEL_MAX    = 0.04   # unused in new logic but kept for compat

# Model C: OU
OU_WINDOW_LONG  = 120
OU_WINDOW_SHORT = 60
OU_THETA_MIN    = 0.08
OU_DE_MEAN      = True

# Model D: ACF
ACF_WINDOW      = 100
ACF1_MAX        = -0.05

# Confluence
MODELS_REQUIRED = 3
CONFIDENCE_MIN  = 0.60
TOP_CONF_MIN    = 0.65

# Vol stability
VOL_STABILITY_TICKS     = 30
VOL_STABILITY_THRESHOLD = 0.12

# Martingale
FIRST_STAKE         = 1.0
MARTINGALE_FACTOR   = 2.7
MARTINGALE_AFTER    = 1
MARTINGALE_MAX_STEP = 3

TARGET_PROFIT   = 90.0
STOP_LOSS       = 100.0

COOLDOWN_MIN    = 100
COOLDOWN_MAX    = 310

RECONNECT_BASE  = 3
RECONNECT_MAX   = 60

TELEGRAM_TOKEN   = os.environ.get("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

LOG_FILE    = "/tmp/r10_er_bot.log"
TRADES_FILE = "/tmp/r10_er_trades.csv"
STATS_FILE  = "/tmp/r10_er_stats.json"
