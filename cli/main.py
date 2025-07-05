"""
Tenso-Metric CLI — Command-line interface for the retrieval engine.

Provides commands for memory management, querying, feedback training,
benchmarking, interactive demo, API serving, and system status.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import click
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from tensor_memory.engine import TensoMetricEngine
from tensor_memory.types import EngineConfig

console = Console()

STATE_DIR = os.environ.get(
    "TENSO_STATE_DIR",
    str(Path(__file__).resolve().parent.parent / "data" / "state"),
)


def _get_engine() -> TensoMetricEngine:
    """Create engine and load persisted state from data/state/."""
    engine = TensoMetricEngine(EngineConfig())
    state_path = Path(STATE_DIR)
    if state_path.exists():
        engine.load_state(str(state_path))
    return engine


def _save_engine(engine: TensoMetricEngine) -> None:
    """Persist engine state to data/state/."""
    engine.save_state(STATE_DIR)


def _run_async(coro):
    """Run an async coroutine synchronously."""
    return asyncio.run(coro)


def _truncate(text: str, length: int = 80) -> str:
    """Truncate text to a maximum length with ellipsis."""
    if len(text) <= length:
        return text
    return text[: length - 3] + "..."


def _score_bar(value: float, width: int = 10) -> str:
    """Render a simple text-based score bar."""
    filled = int(round(value * width))
    filled = max(0, min(width, filled))
    return "[green]" + "\u2588" * filled + "[dim]" + "\u2591" * (width - filled)


def _breakdown_string(breakdown: dict[str, float]) -> str:
    """Format breakdown dict as a compact string."""
    parts = []
    labels = {
        "base_similarity": "base",
        "metric_adjustment": "metric",
        "curvature_boost": "curv",
        "lambda_boost": "lambda",
        "importance_weight": "imp",
    }
    for key, label in labels.items():
        val = breakdown.get(key, 0.0)
        if val != 0.0:
            parts.append(f"{label}={val:+.3f}")
    return " ".join(parts) if parts else "-"


@click.group()
def cli():
    """Tenso-Metric: Tensor-geometric memory retrieval engine."""
    pass


# ---------------------------------------------------------------------------
# add
# ---------------------------------------------------------------------------
@cli.command()
@click.argument("text")
@click.option("--tags", default="", help="Comma-separated tags.")
@click.option("--source", default="cli", help="Source label for the memory.")
def add(text: str, tags: str, source: str):
    """Add a memory to the store."""
    engine = _get_engine()

    tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else []

    with console.status("[bold cyan]Embedding and storing memory..."):
        memory = _run_async(engine.add_memory(text, tags=tag_list, source=source))

    _save_engine(engine)

    panel_content = (
        f"[bold white]ID:[/] [cyan]{memory.id}[/]\n"
        f"[bold white]Text:[/] {_truncate(memory.text, 120)}\n"
        f"[bold white]Importance:[/] [yellow]{memory.importance:.3f}[/]\n"
        f"[bold white]Tags:[/] {', '.join(memory.tags) if memory.tags else '(none)'}\n"
        f"[bold white]Source:[/] {memory.source}"
    )
    console.print(
        Panel(
            panel_content,
            title="[bold green]Memory Stored",
            border_style="green",
            box=box.ROUNDED,
        )
    )


# ---------------------------------------------------------------------------
# query
# ---------------------------------------------------------------------------
@cli.command()
@click.argument("text")
@click.option("--hops", default=3, type=int, help="Geodesic hops.")
@click.option("--context", default=None, type=str, help="Context string for curvature.")
@click.option("--top-k", default=10, type=int, help="Number of results.")
@click.option("--no-geodesic", is_flag=True, help="Disable geodesic multi-hop retrieval.")
def query(text: str, hops: int, context: str | None, top_k: int, no_geodesic: bool):
    """Query memories with the full tensor-geometric pipeline."""
    engine = _get_engine()

    ctx = [context] if context else None

    with console.status("[bold cyan]Running retrieval pipeline..."):
        results = _run_async(
            engine.query(
                text,
                context=ctx,
                use_geodesic=not no_geodesic,
                hops=hops,
                top_k=top_k,
            )
        )

    if not results:
        console.print("[yellow]No results found.[/]")
        return

    table = Table(
        title=f"[bold]Query Results[/] for [cyan]\"{_truncate(text, 60)}\"[/]",
        box=box.SIMPLE_HEAVY,
        show_lines=True,
        title_style="bold white",
    )
    table.add_column("Rank", style="bold white", justify="right", width=5)
    table.add_column("Score", style="bold yellow", justify="right", width=8)
    table.add_column("Hop", style="cyan", justify="center", width=4)
    table.add_column("Text", style="white", min_width=30, max_width=80)
    table.add_column("Tags", style="magenta", width=20)
    table.add_column("Breakdown", style="dim", width=40)

    for i, result in enumerate(results, 1):
        tags_str = ", ".join(result.memory.tags) if result.memory.tags else "-"
        table.add_row(
            str(i),
            f"{result.score:.4f}",
            str(result.hop_number),
            _truncate(result.memory.text, 80),
            _truncate(tags_str, 20),
            _breakdown_string(result.breakdown),
        )

    console.print(table)
    console.print(
        f"\n[dim]Returned {len(results)} results | "
        f"Geodesic: {'off' if no_geodesic else f'{hops} hops'} | "
        f"Top-k: {top_k}[/]"
    )


# ---------------------------------------------------------------------------
# feedback
# ---------------------------------------------------------------------------
@cli.command()
@click.option("--query", "query_text", required=True, help="The query text.")
@click.option("--good", multiple=True, help="IDs of good/relevant results.")
@click.option("--bad", multiple=True, help="IDs of bad/irrelevant results.")
def feedback(query_text: str, good: tuple[str, ...], bad: tuple[str, ...]):
    """Submit contrastive training feedback to the metric layer."""
    if not good or not bad:
        console.print("[red]Both --good and --bad IDs are required for contrastive training.[/]")
        raise SystemExit(1)

    engine = _get_engine()

    good_ids = list(good)
    bad_ids = list(bad)
    triplet_count = len(good_ids) * len(bad_ids)

    with console.status("[bold cyan]Training metric layer..."):
        loss = _run_async(engine.feedback(query_text, good_ids, bad_ids))

    _save_engine(engine)

    stats = engine.get_stats()
    panel_content = (
        f"[bold white]Query:[/] {_truncate(query_text, 100)}\n"
        f"[bold white]Good IDs:[/] [green]{', '.join(good_ids)}[/]\n"
        f"[bold white]Bad IDs:[/] [red]{', '.join(bad_ids)}[/]\n"
        f"[bold white]Triplets trained:[/] {triplet_count}\n"
        f"[bold white]Average loss:[/] [yellow]{loss:.6f}[/]\n"
        f"[bold white]Total training steps:[/] {stats['metric_training_steps']}\n"
        f"[bold white]Running avg loss:[/] {stats['metric_avg_loss']:.6f}"
    )
    console.print(
        Panel(
            panel_content,
            title="[bold green]Feedback Processed",
            border_style="green",
            box=box.ROUNDED,
        )
    )


# ---------------------------------------------------------------------------
# bench
# ---------------------------------------------------------------------------
@cli.command()
@click.option("--trials", default=100, type=int, help="Number of benchmark trials.")
@click.option("--feedback-rounds", default=50, type=int, help="Feedback training rounds.")
def bench(trials: int, feedback_rounds: int):
    """Run the benchmark suite."""
    try:
        from benchmarks.run_benchmarks import run_benchmarks
    except ImportError as exc:
        console.print(
            "[red]Benchmark module not found.[/] "
            "Ensure benchmarks/run_benchmarks.py exists."
        )
        raise SystemExit(1) from exc

    console.print(
        Panel(
            f"[bold white]Trials:[/] {trials}\n"
            f"[bold white]Feedback Rounds:[/] {feedback_rounds}",
            title="[bold cyan]Starting Benchmarks",
            border_style="cyan",
            box=box.ROUNDED,
        )
    )
    run_benchmarks(trials=trials, feedback_rounds=feedback_rounds)


# ---------------------------------------------------------------------------
# demo
# ---------------------------------------------------------------------------
@cli.command()
def demo():
    """Interactive terminal demo with live querying and feedback."""
    engine = _get_engine()

    console.print(
        Panel(
            "[bold white]Tenso-Metric Interactive Demo[/]\n\n"
            "Type a query to search memories. Special commands:\n"
            "  [cyan]/add <text>[/]         Add a memory\n"
            "  [cyan]/feedback[/]           Give feedback on last results\n"
            "  [cyan]/rule <text>[/]        Encode a Lambda rule\n"
            "  [cyan]/stats[/]             Show engine statistics\n"
            "  [cyan]/quit[/]              Exit the demo",
            title="[bold cyan]Interactive Mode",
            border_style="cyan",
            box=box.DOUBLE,
        )
    )

    last_results = []

    while True:
        try:
            user_input = Prompt.ask("\n[bold cyan]tenso[/]")
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Exiting.[/]")
            break

        user_input = user_input.strip()
        if not user_input:
            continue

        # ------- /quit -------
        if user_input.lower() in ("/quit", "/exit", "/q"):
            _save_engine(engine)
            console.print("[dim]State saved. Exiting.[/]")
            break

        # ------- /add -------
        if user_input.lower().startswith("/add "):
            add_text = user_input[5:].strip()
            if not add_text:
                console.print("[yellow]Usage: /add <text>[/]")
                continue
            with console.status("[bold cyan]Adding memory..."):
                memory = _run_async(engine.add_memory(add_text, source="demo"))
            _save_engine(engine)
            console.print(
                f"[green]Stored[/] [cyan]{memory.id}[/] "
                f"(importance: {memory.importance:.3f})"
            )
            continue

        # ------- /feedback -------
        if user_input.lower() == "/feedback":
            if not last_results:
                console.print("[yellow]No previous query results to give feedback on.[/]")
                continue

            console.print("[bold]Last results:[/]")
            for i, r in enumerate(last_results, 1):
                console.print(
                    f"  [cyan]{i}[/]. [{r.memory.id}] "
                    f"{_truncate(r.memory.text, 60)} "
                    f"(score: {r.score:.4f})"
                )

            try:
                good_input = Prompt.ask(
                    "[green]Good result numbers (comma-separated)[/]"
                )
                bad_input = Prompt.ask(
                    "[red]Bad result numbers (comma-separated)[/]"
                )
            except (KeyboardInterrupt, EOFError):
                console.print("[dim]Feedback cancelled.[/]")
                continue

            try:
                good_indices = [
                    int(x.strip()) - 1
                    for x in good_input.split(",")
                    if x.strip()
                ]
                bad_indices = [
                    int(x.strip()) - 1
                    for x in bad_input.split(",")
                    if x.strip()
                ]
            except ValueError:
                console.print("[red]Invalid input. Use numbers separated by commas.[/]")
                continue

            good_ids = [
                last_results[i].memory.id
                for i in good_indices
                if 0 <= i < len(last_results)
            ]
            bad_ids = [
                last_results[i].memory.id
                for i in bad_indices
                if 0 <= i < len(last_results)
            ]

            if not good_ids or not bad_ids:
                console.print("[yellow]Need at least one good and one bad ID.[/]")
                continue

            last_query_text = Prompt.ask(
                "[bold]Query text for feedback[/]",
                default="(last query)",
            )

            with console.status("[bold cyan]Training metric..."):
                loss = _run_async(engine.feedback(last_query_text, good_ids, bad_ids))
            _save_engine(engine)
            console.print(
                f"[green]Feedback applied.[/] Loss: [yellow]{loss:.6f}[/] | "
                f"Steps: {engine.metric.training_steps}"
            )
            continue

        # ------- /rule -------
        if user_input.lower().startswith("/rule "):
            rule_text = user_input[6:].strip()
            if not rule_text:
                console.print("[yellow]Usage: /rule <rule text>[/]")
                continue
            with console.status("[bold cyan]Encoding rule..."):
                _run_async(engine.encode_rule_text(rule_text, boost=0.15))
            _save_engine(engine)
            console.print(f"[green]Rule encoded:[/] {_truncate(rule_text, 80)}")
            continue

        # ------- /stats -------
        if user_input.lower() == "/stats":
            stats = engine.get_stats()
            stats_text = (
                f"[bold white]Memories:[/] {stats['memory_count']}\n"
                f"[bold white]Queries:[/] {stats['query_count']}\n"
                f"[bold white]Feedback rounds:[/] {stats['feedback_count']}\n"
                f"[bold white]Metric steps:[/] {stats['metric_training_steps']}\n"
                f"[bold white]Metric avg loss:[/] {stats['metric_avg_loss']:.6f}\n"
                f"[bold white]Lambda anchors:[/] {stats['lambda_stats'].get('anchor_count', 0)}\n"
                f"[bold white]Curvature active:[/] {stats['curvature_active']}\n"
                f"[bold white]Curvature coherence:[/] {stats['curvature_coherence']:.3f}\n"
                f"[bold white]Cache hits/misses:[/] "
                f"{stats['cache_stats']['hits']}/{stats['cache_stats']['misses']}\n"
                f"[bold white]Avg query time:[/] {stats['avg_query_time_ms']:.1f}ms"
            )
            console.print(
                Panel(
                    stats_text,
                    title="[bold cyan]Engine Stats",
                    border_style="cyan",
                    box=box.ROUNDED,
                )
            )
            continue

        # ------- Default: query -------
        with console.status("[bold cyan]Querying..."):
            results = _run_async(engine.query(user_input, top_k=10))

        last_results = results

        if not results:
            console.print("[yellow]No results found.[/]")
            continue

        table = Table(
            box=box.SIMPLE,
            show_lines=False,
            padding=(0, 1),
        )
        table.add_column("#", style="bold white", justify="right", width=3)
        table.add_column("Score", justify="right", width=7)
        table.add_column("Bar", width=12)
        table.add_column("Hop", style="cyan", justify="center", width=4)
        table.add_column("Text", style="white", min_width=30, max_width=70)
        table.add_column("Tags", style="magenta", width=15)

        max_score = max(r.score for r in results) if results else 1.0

        for i, r in enumerate(results, 1):
            normalized = r.score / max_score if max_score > 0 else 0
            bar_str = _score_bar(normalized, width=10)
            tags_str = ", ".join(r.memory.tags) if r.memory.tags else "-"

            # Color score by quality
            if normalized > 0.8:
                score_style = "[bold green]"
            elif normalized > 0.5:
                score_style = "[yellow]"
            else:
                score_style = "[dim red]"

            table.add_row(
                str(i),
                f"{score_style}{r.score:.4f}[/]",
                bar_str,
                str(r.hop_number),
                _truncate(r.memory.text, 70),
                _truncate(tags_str, 15),
            )

        console.print(table)

        # Show breakdown for top result
        top = results[0]
        bd = top.breakdown
        breakdown_parts = []
        component_colors = {
            "base_similarity": "white",
            "metric_adjustment": "blue",
            "curvature_boost": "magenta",
            "lambda_boost": "cyan",
            "importance_weight": "yellow",
        }
        for key, color in component_colors.items():
            val = bd.get(key, 0.0)
            if val != 0.0:
                breakdown_parts.append(f"[{color}]{key}: {val:+.4f}[/]")

        if breakdown_parts:
            console.print(
                "\n[dim]Top result breakdown:[/] " + " | ".join(breakdown_parts)
            )


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------
@cli.command()
@click.option("--port", default=8765, type=int, help="Server port.")
@click.option("--host", default="0.0.0.0", type=str, help="Server host.")
def serve(port: int, host: str):
    """Start the API server via uvicorn."""
    try:
        import uvicorn
    except ImportError as exc:
        console.print("[red]uvicorn not installed.[/] Run: pip install uvicorn")
        raise SystemExit(1) from exc

    console.print(
        Panel(
            f"[bold white]Host:[/] {host}\n"
            f"[bold white]Port:[/] {port}\n"
            f"[bold white]State:[/] {STATE_DIR}",
            title="[bold cyan]Starting Tenso-Metric API Server",
            border_style="cyan",
            box=box.ROUNDED,
        )
    )

    uvicorn.run(
        "api.server:app",
        host=host,
        port=port,
        reload=False,
        log_level="info",
    )


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------
@cli.command()
def status():
    """Show system status: store, metric, lambda, curvature, cache."""
    engine = _get_engine()
    stats = engine.get_stats()
    lambda_stats = stats["lambda_stats"]
    cache = stats["cache_stats"]

    # Store info
    store_text = (
        f"[bold white]Memories stored:[/] [cyan]{stats['memory_count']}[/]\n"
        f"[bold white]Queries executed:[/] {stats['query_count']}\n"
        f"[bold white]Avg query time:[/] {stats['avg_query_time_ms']:.1f}ms"
    )

    # Metric info
    metric_text = (
        f"[bold white]Training steps:[/] {stats['metric_training_steps']}\n"
        f"[bold white]Avg loss:[/] [yellow]{stats['metric_avg_loss']:.6f}[/]\n"
        f"[bold white]Feedback rounds:[/] {stats['feedback_count']}"
    )

    # Lambda info
    anchor_count = lambda_stats.get("anchor_count", 0)
    category_count = lambda_stats.get("category_count", 0)
    active_projections = lambda_stats.get("active_projections", 0)
    projection_rank = lambda_stats.get("projection_rank", 0)
    lambda_text = (
        f"[bold white]Concept anchors:[/] [cyan]{anchor_count}[/]\n"
        f"[bold white]Category biases:[/] {category_count}\n"
        f"[bold white]Query projection:[/] "
        f"{'[green]' + str(active_projections) + '/' + str(projection_rank) + ' active[/]' if active_projections > 0 else '[dim]inactive[/]'}"
    )

    # Curvature info
    curvature_text = (
        f"[bold white]Active:[/] "
        f"{'[green]yes[/]' if stats['curvature_active'] else '[dim]no[/]'}\n"
        f"[bold white]Coherence:[/] {stats['curvature_coherence']:.4f}"
    )

    # Cache info
    total_cache = cache["hits"] + cache["misses"]
    hit_rate = cache["hits"] / total_cache * 100 if total_cache > 0 else 0.0
    cache_text = (
        f"[bold white]Hits:[/] [green]{cache['hits']}[/]\n"
        f"[bold white]Misses:[/] {cache['misses']}\n"
        f"[bold white]Hit rate:[/] {hit_rate:.1f}%"
    )

    # Ablation flags
    abl = stats["ablation"]
    flags = []
    for layer_name, active in abl.items():
        marker = "[green]ON[/]" if active else "[red]OFF[/]"
        flags.append(f"  {layer_name}: {marker}")
    ablation_text = "\n".join(flags)

    # Assemble panels
    from rich.columns import Columns

    panels = [
        Panel(store_text, title="[bold]Store", border_style="cyan", box=box.ROUNDED),
        Panel(metric_text, title="[bold]Metric", border_style="yellow", box=box.ROUNDED),
        Panel(lambda_text, title="[bold]Lambda", border_style="magenta", box=box.ROUNDED),
        Panel(curvature_text, title="[bold]Curvature", border_style="blue", box=box.ROUNDED),
        Panel(cache_text, title="[bold]Cache", border_style="green", box=box.ROUNDED),
        Panel(ablation_text, title="[bold]Ablation Flags", border_style="dim", box=box.ROUNDED),
    ]

    console.print(
        Panel(
            Columns(panels, equal=True, expand=True),
            title="[bold cyan]Tenso-Metric Engine Status",
            border_style="cyan",
            box=box.DOUBLE,
        )
    )


# ---------------------------------------------------------------------------
# rule
# ---------------------------------------------------------------------------
@cli.command()
@click.argument("text")
@click.option("--boost", default=0.15, type=float, help="Boost strength for the rule.")
def rule(text: str, boost: float):
    """Encode a persistent Lambda rule into the retrieval geometry."""
    engine = _get_engine()

    with console.status("[bold cyan]Embedding and encoding rule..."):
        _run_async(engine.encode_rule_text(text, boost=boost))

    _save_engine(engine)

    lambda_stats = engine.lambda_layer.stats()
    console.print(
        Panel(
            f"[bold white]Rule:[/] {_truncate(text, 120)}\n"
            f"[bold white]Boost:[/] [yellow]{boost:.3f}[/]\n"
            f"[bold white]Total anchors:[/] [cyan]{lambda_stats.get('anchor_count', 0)}[/]",
            title="[bold green]Lambda Rule Encoded",
            border_style="green",
            box=box.ROUNDED,
        )
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    cli()
