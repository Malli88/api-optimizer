# API Optimizer for Agent Zero

A comprehensive Python package for optimizing API costs through intelligent caching, model routing, cost monitoring, and prompt optimization.

## 🎯 Key Features

| Feature | Description | Savings |
|---------|-------------|--------|
| **Response Caching** | Cache responses with semantic similarity matching | 30-60% |
| **Smart Model Routing** | Route queries to optimal models by complexity | 50-80% |
| **Cost Monitoring** | Track usage, set budgets, get alerts | Prevents overspending |
| **Prompt Optimization** | Compress prompts, reduce tokens | 10-30% |

## 🚀 Quick Start

### Installation

```bash
cd /a0/usr/projects/agent0_improvements
pip install -r api_optimizer/requirements.txt
```

### Basic Usage with OpenRouter

```python
from api_optimizer import OptimizedClient
import os

# Initialize with OpenRouter (recommended - unified access to all models)
client = OptimizedClient(
    openrouter_api_key=os.getenv("OPENROUTER_API_KEY"),
    enable_cache=True,
    enable_router=True,
    enable_monitor=True
)

# Simple query → automatically routes to gpt-4o-mini (cheap)
result = client.chat([
    {"role": "user", "content": "What is 2+2?"}
])
print(f"Model: {result.model}")  # openai/gpt-4o-mini
print(f"Cost: ${result.cost:.6f}")

# Complex query → automatically routes to claude-opus-4 (powerful)
result = client.chat([
    {"role": "user", "content": "Analyze this codebase architecture and suggest improvements..."}
])
print(f"Model: {result.model}")  # anthropic/claude-opus-4.5
```

## 📋 Model Routing Configuration

The router automatically selects models based on query complexity:

| Complexity | Model | Cost (per 1M tokens) |
|------------|-------|---------------------|
| **Simple** | `openai/gpt-4o-mini` | $0.15 in / $0.60 out |
| **Medium** | `openai/gpt-4o-mini` | $0.15 in / $0.60 out |
| **Complex** | `anthropic/claude-opus-4.5` | $15 in / $75 out |
| **Critical** | `anthropic/claude-opus-4.5` | $15 in / $75 out |

## 🔧 Configuration

Copy `config.example.yaml` to `config.yaml` and customize:

```yaml
# API Keys - Using OpenRouter as unified provider
api_keys:
  openrouter: "${OPENROUTER_API_KEY}"

# OpenRouter Configuration
openrouter:
  api_base: "https://openrouter.ai/api/v1"
  extra_headers:
    HTTP-Referer: "https://agent-zero.ai/"
    X-Title: "Agent Zero"

# Model Router Settings
router:
  enabled: true
  default_model: "openai/gpt-4o-mini"
  complexity_routing:
    simple:
      preferred: "openai/gpt-4o-mini"
    complex:
      preferred: "anthropic/claude-opus-4.5"
```

## 📊 Cost Monitoring

```python
# Get usage statistics
stats = client.monitor.get_stats()
print(f"Today's cost: ${stats['daily_cost']:.2f}")
print(f"Monthly cost: ${stats['monthly_cost']:.2f}")

# Set budget alerts
client.monitor.set_budget(
    daily=10.00,
    weekly=50.00,
    monthly=150.00
)

# Export usage report
client.monitor.export_report("usage_report.csv")
```

## 🗄️ Response Caching

```python
# First call - hits API
result1 = client.chat([{"role": "user", "content": "What is Python?"}])
print(f"Cached: {result1.cached}")  # False

# Second identical call - returns cached response
result2 = client.chat([{"role": "user", "content": "What is Python?"}])
print(f"Cached: {result2.cached}")  # True
print(f"Cost: ${result2.cost}")     # $0.00 (free!)

# Similar query - semantic cache hit
result3 = client.chat([{"role": "user", "content": "Explain Python programming"}])
print(f"Cached: {result3.cached}")  # True (semantic match)
```

## 📁 Package Structure

```
api_optimizer/
├── __init__.py          # Public API exports
├── client.py            # Unified OptimizedClient
├── router.py            # Smart model routing
├── cache.py             # Response caching
├── monitor.py           # Cost monitoring
├── optimizer.py         # Prompt optimization
├── config.py            # Configuration management
├── utils.py             # Utility functions
├── config.example.yaml  # Example configuration
├── requirements.txt     # Dependencies
└── examples/
    └── basic_usage.py   # Usage examples
```

## 🔑 Environment Variables

```bash
# Required - OpenRouter API key
export OPENROUTER_API_KEY="sk-or-..."

# Optional - Direct provider keys (if not using OpenRouter)
export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
```

## 💡 Tips for Maximum Savings

1. **Enable caching** for repetitive queries (30-60% savings)
2. **Use model routing** to avoid expensive models for simple tasks (50-80% savings)
3. **Set budget alerts** to prevent unexpected costs
4. **Monitor usage** regularly to identify optimization opportunities
5. **Use OpenRouter** for unified billing and model access

## 📄 License

MIT License - Feel free to use and modify!
