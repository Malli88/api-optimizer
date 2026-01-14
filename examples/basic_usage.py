#!/usr/bin/env python3
"""Basic usage examples for the API Optimizer package.

This script demonstrates the main features of the api_optimizer package.
Make sure to set your API keys before running:

    export OPENAI_API_KEY="your-key"
    export ANTHROPIC_API_KEY="your-key"

Or pass them directly to the client.
"""

import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from api_optimizer import (
    OptimizedClient,
    ResponseCache,
    ModelRouter,
    CostMonitor,
    PromptOptimizer,
    BudgetConfig,
    TaskComplexity,
    RoutingRule,
)


def example_basic_usage():
    """Basic usage with OptimizedClient."""
    print("
" + "="*60)
    print("Example 1: Basic OptimizedClient Usage")
    print("="*60)

    # Initialize client with all optimizations enabled
    client = OptimizedClient(
        enable_cache=True,
        enable_router=True,
        enable_monitor=True,
        enable_optimizer=False,  # Manual optimization in this example
        default_provider="openai"
    )

    # Simple completion
    print("
Sending request...")

    # Note: This will fail without valid API keys
    # Uncomment to test with real keys:
    # result = client.chat([
    #     {"role": "user", "content": "What is 2 + 2?"}
    # ])
    # print(f"Response: {result.content}")
    # print(f"Model: {result.model}")
    # print(f"Cost: ${result.cost:.6f}")
    # print(f"Cached: {result.cached}")

    print("(Skipped - requires API key)")

    return client


def example_caching():
    """Demonstrate response caching."""
    print("
" + "="*60)
    print("Example 2: Response Caching")
    print("="*60)

    # Create a cache instance
    cache = ResponseCache(
        db_path="/tmp/example_cache.db",
        default_ttl=3600,  # 1 hour
        similarity_threshold=0.90
    )

    # Store some responses
    print("
Storing responses in cache...")

    cache.set(
        prompt="What is the capital of France?",
        response="The capital of France is Paris.",
        model="gpt-4o-mini"
    )

    cache.set(
        prompt="Explain machine learning in simple terms.",
        response="Machine learning is a type of AI where computers learn patterns from data...",
        model="gpt-4o"
    )

    # Exact match retrieval
    print("
Trying exact match...")
    result = cache.get("What is the capital of France?")
    if result:
        response, match_type = result
        print(f"  Match type: {match_type}")
        print(f"  Response: {response[:50]}...")

    # Semantic match retrieval
    print("
Trying semantic match...")
    result = cache.get("What city is the capital of France?")
    if result:
        response, match_type = result
        print(f"  Match type: {match_type}")
        print(f"  Response: {response[:50]}...")
    else:
        print("  No semantic match found (threshold may be too high)")

    # Cache statistics
    stats = cache.get_stats()
    print(f"
Cache Statistics:")
    print(f"  Total entries: {stats.total_entries}")
    print(f"  Total hits: {stats.total_hits}")
    print(f"  Hit rate: {stats.hit_rate:.2%}")

    # Cleanup
    cache.clear()
    print("
Cache cleared.")


def example_routing():
    """Demonstrate smart model routing."""
    print("
" + "="*60)
    print("Example 3: Smart Model Routing")
    print("="*60)

    router = ModelRouter(
        default_model="gpt-4o-mini",
        cost_optimization=True
    )

    # Test different prompts
    test_prompts = [
        ("What is 2+2?", "Simple math"),
        ("Summarize this article about climate change.", "Medium task"),
        ("Analyze the economic implications of AI on global markets, comparing historical technological revolutions and providing step-by-step reasoning.", "Complex analysis"),
        ("Review this legal contract for compliance issues. This is critical.", "Critical task"),
    ]

    print("
Routing decisions for different prompts:
")

    for prompt, description in test_prompts:
        decision = router.route(prompt)
        print(f"  {description}:")
        print(f"    Complexity: {decision.complexity.value}")
        print(f"    Model: {decision.model}")
        print(f"    Est. cost: ${decision.estimated_cost:.6f}")
        print()

    # Add custom routing rule
    print("Adding custom rule for code-related tasks...")
    router.add_rule(RoutingRule(
        name="code_tasks",
        condition=lambda prompt, meta: "code" in prompt.lower() or "programming" in prompt.lower(),
        model="gpt-4o",
        priority=100
    ))

    decision = router.route("Write Python code to sort a list")
    print(f"
  Code task routed to: {decision.model}")
    print(f"  Reason: {decision.reason}")

    # Cost comparison
    print("
Cost estimates across all models:")
    costs = router.estimate_costs("A medium-length prompt for testing purposes.")
    for model, cost in list(costs.items())[:5]:
        print(f"  {model}: ${cost:.6f}")


def example_monitoring():
    """Demonstrate cost monitoring."""
    print("
" + "="*60)
    print("Example 4: Cost Monitoring")
    print("="*60)

    # Create monitor with budget
    monitor = CostMonitor(
        db_path="/tmp/example_usage.db",
        budget=BudgetConfig(
            daily_limit=10.0,
            monthly_limit=100.0,
            alert_threshold=0.8,
            hard_cap=False
        ),
        alert_callback=lambda alert: print(f"  ⚠️ ALERT: {alert.message}")
    )

    # Simulate some usage
    print("
Simulating API usage...")

    usage_data = [
        ("gpt-4o-mini", "openai", 500, 200),
        ("gpt-4o-mini", "openai", 300, 150),
        ("gpt-4o", "openai", 1000, 500),
        ("claude-3-5-sonnet-20241022", "anthropic", 800, 400),
    ]

    for model, provider, input_tok, output_tok in usage_data:
        record = monitor.record_usage(
            model=model,
            provider=provider,
            input_tokens=input_tok,
            output_tokens=output_tok
        )
        print(f"  Recorded: {model} - ${record.cost:.6f}")

    # Get summaries
    print("
Usage Summary:")
    daily = monitor.get_daily_summary()
    print(f"  Today: ${daily.total_cost:.4f} ({daily.total_requests} requests)")
    print(f"  Tokens: {daily.total_tokens:,}")

    print("
By Model:")
    for model, data in daily.by_model.items():
        print(f"  {model}: ${data['cost']:.4f} ({data['requests']} requests)")

    print("
By Provider:")
    for provider, data in daily.by_provider.items():
        print(f"  {provider}: ${data['cost']:.4f}")

    # Check budget
    print("
Budget Check:")
    allowed, reason = monitor.check_budget(estimated_cost=5.0)
    print(f"  $5.00 request allowed: {allowed}")

    # Export (optional)
    # monitor.export_json("/tmp/usage_report.json")
    # print("
Exported to /tmp/usage_report.json")

    # Cleanup
    monitor.clear_history()


def example_optimization():
    """Demonstrate prompt optimization."""
    print("
" + "="*60)
    print("Example 5: Prompt Optimization")
    print("="*60)

    optimizer = PromptOptimizer(
        aggressive=False,
        preserve_formatting=True
    )

    # Verbose prompt to optimize
    verbose_prompt = """
    I would like you to please help me with the following task.
    In order to complete this task successfully, you should take 
    into consideration all of the various different factors that 
    might be relevant to the situation at hand.

    Due to the fact that this is an important request, I need you
    to make sure to provide a comprehensive and detailed response
    that covers all the basic fundamentals of the topic.

    Could you please explain what machine learning is and how it
    works in today's day and age? Please be sure to include
    examples if possible.
    """

    print("
Original prompt:")
    print("-" * 40)
    print(verbose_prompt[:200] + "...")

    # Optimize
    result = optimizer.optimize(verbose_prompt)

    print("
Optimized prompt:")
    print("-" * 40)
    print(result.optimized_text[:200] + "...")

    print(f"
Results:")
    print(f"  Original tokens: {result.original_tokens}")
    print(f"  Optimized tokens: {result.optimized_tokens}")
    print(f"  Tokens saved: {result.tokens_saved}")
    print(f"  Savings: {result.savings_percent:.1f}%")
    print(f"  Optimizations applied: {result.optimizations_applied}")

    if result.suggestions:
        print(f"
Suggestions:")
        for suggestion in result.suggestions:
            print(f"  - {suggestion}")

    # Token estimation
    print("
Token Estimation:")
    estimate = optimizer.estimate_tokens(
        "A sample prompt for cost estimation",
        model="gpt-4o",
        expected_output_ratio=2.0
    )
    print(f"  Input tokens: {estimate.token_count}")
    print(f"  Est. input cost: ${estimate.estimated_cost_input:.6f}")
    print(f"  Est. output cost: ${estimate.estimated_cost_output:.6f}")


def example_full_integration():
    """Full integration example."""
    print("
" + "="*60)
    print("Example 6: Full Integration")
    print("="*60)

    print("""
    In a real application, you would use OptimizedClient like this:

    ```python
    from api_optimizer import OptimizedClient

    # Initialize once
    client = OptimizedClient(
        openai_api_key="sk-...",
        enable_cache=True,
        enable_router=True,
        enable_monitor=True
    )

    # Use throughout your application
    result = client.chat([
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain quantum computing."}
    ])

    # The client automatically:
    # 1. Checks cache for similar previous responses
    # 2. Routes to optimal model based on complexity
    # 3. Records usage and checks budget
    # 4. Caches the response for future use

    print(f"Response: {result.content}")
    print(f"Model used: {result.model}")
    print(f"Cost: ${result.cost:.6f}")
    print(f"From cache: {result.cached}")

    # Check your savings
    stats = client.get_cache_stats()
    print(f"Cache hit rate: {stats.hit_rate:.2%}")
    print(f"Total saved: ${stats.total_cost_saved:.2f}")

    # Monitor spending
    summary = client.get_usage_summary("monthly")
    print(f"Monthly spend: ${summary.total_cost:.2f}")
    ```
    """)


def main():
    """Run all examples."""
    print("
" + "#"*60)
    print("# API Optimizer - Usage Examples")
    print("#"*60)

    # Run examples that don't require API keys
    example_basic_usage()
    example_caching()
    example_routing()
    example_monitoring()
    example_optimization()
    example_full_integration()

    print("
" + "="*60)
    print("All examples completed!")
    print("="*60)
    print("
To use with real API calls, set your API keys:")
    print("  export OPENAI_API_KEY='your-key'")
    print("  export ANTHROPIC_API_KEY='your-key'")
    print()


if __name__ == "__main__":
    main()
