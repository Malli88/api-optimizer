
"""API Optimizer - A comprehensive toolkit for optimizing API costs.

This package provides tools for:
- Response caching (exact and semantic matching)
- Smart model routing based on task complexity
- Cost monitoring and budget management
- Prompt optimization to reduce token usage

Quick Start:
    from api_optimizer import OptimizedClient

    client = OptimizedClient(
        openai_api_key="your-key",
        enable_cache=True,
        enable_router=True,
        enable_monitor=True
    )

    result = client.chat([
        {"role": "user", "content": "Hello, how are you?"}
    ])

    print(result.content)
    print(f"Cost: ${result.cost:.6f}")
"""

__version__ = "0.1.0"
__author__ = "API Optimizer Team"

# Main client
from .client import OptimizedClient, CompletionResult, BudgetExceededError

# Configuration
from .config import (
    Config,
    OptimizedClientConfig,
    CacheConfig,
    RouterConfig,
    MonitorConfig,
    OptimizerConfig,
    ProviderConfig,
    load_config,
    save_config,
    create_default_config
)

# Cache
from .cache import (
    ResponseCache,
    CacheEntry,
    CacheStats,
    EmbeddingProvider,
    SimpleEmbeddingProvider,
    OpenAIEmbeddingProvider
)

# Router
from .router import (
    ModelRouter,
    ModelConfig,
    RoutingRule,
    RoutingDecision,
    TaskComplexity,
    Provider,
    ComplexityAnalyzer,
    DEFAULT_MODELS
)

# Monitor
from .monitor import (
    CostMonitor,
    UsageRecord,
    UsageSummary,
    BudgetConfig,
    Alert,
    AlertLevel
)

# Optimizer
from .optimizer import (
    PromptOptimizer,
    OptimizationResult,
    TokenEstimate,
    OptimizationType
)

# Utilities
from .utils import (
    count_tokens,
    estimate_cost,
    hash_content,
    normalize_prompt,
    format_messages,
    TokenBudget
)

__all__ = [
    # Version
    "__version__",

    # Main client
    "OptimizedClient",
    "CompletionResult",
    "BudgetExceededError",

    # Configuration
    "Config",
    "OptimizedClientConfig",
    "CacheConfig",
    "RouterConfig",
    "MonitorConfig",
    "OptimizerConfig",
    "ProviderConfig",
    "load_config",
    "save_config",
    "create_default_config",

    # Cache
    "ResponseCache",
    "CacheEntry",
    "CacheStats",
    "EmbeddingProvider",
    "SimpleEmbeddingProvider",
    "OpenAIEmbeddingProvider",

    # Router
    "ModelRouter",
    "ModelConfig",
    "RoutingRule",
    "RoutingDecision",
    "TaskComplexity",
    "Provider",
    "ComplexityAnalyzer",
    "DEFAULT_MODELS",

    # Monitor
    "CostMonitor",
    "UsageRecord",
    "UsageSummary",
    "BudgetConfig",
    "Alert",
    "AlertLevel",

    # Optimizer
    "PromptOptimizer",
    "OptimizationResult",
    "TokenEstimate",
    "OptimizationType",

    # Utilities
    "count_tokens",
    "estimate_cost",
    "hash_content",
    "normalize_prompt",
    "format_messages",
    "TokenBudget",
]
