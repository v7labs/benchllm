"""benchllm CLI tool for running, evaluating, and managing LLM tests.

This CLI provides commands to:
- Run the test suites and evaluate LLM responses
- Evaluate prediction results
- Add new tests to a suite
- List all tests in a suite
"""

from pathlib import Path
from typing import Annotated, Optional
from uuid import uuid4

import typer

from benchllm.cli import add_test, evaluate_predictions, list_tests, run_suite
from benchllm.cli.utils import output_dir_factory

app = typer.Typer(add_completion=False)


@app.command(help="Run tests and evaluations.")
def run(
    output_dir: Annotated[
        Path, typer.Option(help="Output directory to save evaluation reports into.", default_factory=output_dir_factory)
    ],
    file_or_dir: Annotated[
        Optional[list[Path]],
        typer.Argument(
            help="Paths to python files or directories implemented @benchllm.test functions.",
            exists=True,
            resolve_path=True,
        ),
    ] = None,
    model: Annotated[str, typer.Option(help="Model to use to run the evaluation.")] = "gpt-3",
    eval: Annotated[bool, typer.Option(help="Run final evaluation.")] = True,
    workers: Annotated[int, typer.Option(help="Number of workers to use to run the evaluation.")] = 1,
    retry_count: Annotated[int, typer.Option(help="Rerun tests to spot flaky output")] = 1,
    evaluator: Annotated[str, typer.Option(help="Evaluator to use to run the evaluation.")] = "semantic",
    cache: Annotated[str, typer.Option(help="Type of cache to use.")] = "file",
) -> None:
    """Runs tests and optionally evaluates with specified model and evaluator.

    Parameters:
                output_dir - directory to save evaluation reports
                file_or_dir - python files or directories with @benchllm.test functions
                model - identifier for tests and evaluation
                eval - bool to run evaluation after tests
                workers - number workers to use
                retry_count - number times to rerun tests
                evaluator - evaluation strategy to use
                cache - cache backend to use
    Returns: None
    """
    if not file_or_dir:
        file_or_dir = [Path.cwd()]

    success = run_suite(
        file_search_paths=file_or_dir,
        model=model,
        output_dir=output_dir,
        workers=workers,
        evaluator_name=evaluator,
        no_eval=not eval,
        retry_count=retry_count,
        cache=cache,
    )
    if not success:
        raise typer.Exit(code=1)


@app.command(help="Evaluate predictions")
def eval(
    file_or_dir: Annotated[
        list[Path],
        typer.Argument(
            help="Paths to json files or directories containing json files to evaluate.",
            exists=True,
            resolve_path=True,
        ),
    ],
    output_dir: Annotated[
        Path, typer.Option(help="Output directory to save evaluation reports into.", default_factory=output_dir_factory)
    ],
    model: Annotated[str, typer.Option(help="Model to use to run the evaluation.")] = "gpt-3",
    workers: Annotated[int, typer.Option(help="Number of workers to use to run the evaluation.")] = 1,
    evaluator: Annotated[str, typer.Option(help="Evaluator to use to run the evaluation.")] = "semantic",
    cache: Annotated[str, typer.Option(help="Type of cache to use.")] = "file",
) -> None:
    """Evaluates prediction files with specified model and evaluator.

    Parameters:
                file_or_dir - list of paths to files or dirs with prediction results
                output_dir - directory to save report to
                model - model identifier for evaluation
                workers - number workers to use
                evaluator - evaluation strategy to use
                cache - cache backend to use
    Returns: None
    """
    success = evaluate_predictions(
        file_or_dir=file_or_dir,
        model=model,
        output_dir=output_dir,
        workers=workers,
        evaluator_name=evaluator,
        cache=cache,
    )
    if not success:
        raise typer.Exit(code=1)


@app.command(help="Add a new test case to a suite.")
def add(
    suite_path: Annotated[Optional[Path], typer.Argument(help="Test suite directory.")],
    input: Annotated[str, typer.Option(help="Input prompt to send to your model.")],
    expected: Annotated[
        list[str], typer.Option(help="Expected output prompt. You can use this option multiple times.")
    ],
    name: Annotated[
        str,
        typer.Option(
            help="Name of the test case. Generated UUID when not specified.",
            default_factory=uuid4,
        ),
    ],
    overwrite: Annotated[bool, typer.Option(help="Overwrite existing test case.")] = False,
) -> None:
    """Adds a new test to test suite.

    Parameters:
                suite_path - path to test suite
                input - prompt to test LLM
                expected - 1 or more expected outputs
                name - name of the test; if not specified generated with UUID
                overwrite - bool to overwrite existing test cases
    Returns: None
    """
    add_test(input=input, expected=expected, name=name, overwrite=overwrite, suite_path=suite_path)


@app.command(help="List all tests.")
def tests(suite_path: Annotated[Path, typer.Argument(help="Test suite directory.")]) -> None:
    """Lists all tests in given test suite.

    Parameters:
                suite_path - path to test suite
    Returns: None
    """
    list_tests(suite_path=suite_path)


def main() -> None:
    """Main entry-point for the CLI."""
    app()


if __name__ == "__main__":
    main()
