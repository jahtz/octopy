# SPDX-License-Identifier: Apache-2.0
import logging
from importlib.metadata import version
from pathlib import Path

import click
from PIL import Image
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from .predict import Precision, PredictionMode, Predictor, TextDirection
from .util import expand_glob, setup_logging

__all__ = ['Predictor']

logger = logging.getLogger(__name__)

# Allow images up to 400 megapixels.
Image.MAX_IMAGE_PIXELS = 20_000 ** 2


@click.group(
    epilog='Developed at Centre for Philology and Digitality (ZPD), University of Würzburg'
)
@click.pass_context
@click.version_option(
    version=version('octopy'), 
    prog_name='octopy'
)
@click.option(
    '-v', '--verbose', 'verbosity',
    count=True,
    help='Increase logging verbosity (-v: WARNING, -vv: INFO, -vvv: DEBUG). Default: ERROR.'
)
def cli(ctx, verbosity: int) -> None:
    """
    Octopy: Document layout analysis and segmentation using Kraken.
    """
    setup_logging(verbosity)


@cli.command(
    'predict', 
    short_help='Run Kraken layout analysis'
)
@click.argument(
    'images', 
    type=click.Path(), 
    callback=expand_glob, 
    nargs=-1, 
    required=True
)
@click.option(
     '-m', '--model',
    help="Path to a custom Kraken segmentation model. If omitted, Kraken's default blla model is used.",
    type=click.Path(exists=True, dir_okay=False, resolve_path=True, path_type=Path),
)
@click.option(
    '-o', '--output',
    help='Output directory for generated PAGE-XML files. Defaults to the directory of each input image.',
    type=click.Path(file_okay=False, path_type=Path),
)
@click.option(
    '--mapping',
    help='Path to a JSON file defining the mapping from model region classes to PAGE-XML elements. '
         'If omitted, the default Octopy mapping is used.',
    type=click.Path(exists=True, dir_okay=False, resolve_path=True, path_type=Path),
)
@click.option(
    '-d', '--device',
    help='Processing device (e.g. "cpu", "cuda:0", or "auto" for automatic device selection).',
    type=click.STRING,
    default='auto',
    show_default=True,
)
@click.option(
    '--threads',
    help='Number of threads used for intra-op parallelisation.',
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
)
@click.option(
    '--batch-size',
    help='Number of images processed in a single inference batch.',
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
)
@click.option(
    '--compile', 'compile_model',
    help='Compile the model forward pass using PyTorch compilation.',
    is_flag=True,
    default=False,
)
@click.option(
    '--precision',
    help='Numerical precision used for inference. Lower precision may improve performance on supported hardware.',
    type=click.Choice([
        'transformer-engine',
        'transformer-engine-float16',
        '16-true',
        '16-mixed',
        'bf16-true',
        'bf16-mixed',
        '32-true',
        '64-true',
    ]),
    default='32-true',
    show_default=True,
)
@click.option(
    '--mode',
    help='Segmentation output to generate. The effective output is limited by what the selected model provides.',
    type=click.Choice(['LINE', 'REGION', 'ALL']),
    default='ALL',
    show_default=True,
)
@click.option(
    '--direction',
    help='Principal text direction of the document.',
    type=click.Choice([
        'horizontal-lr',
        'horizontal-rl',
        'vertical-lr',
        'vertical-rl',
    ]),
    default='horizontal-lr',
    show_default=True,
)
@click.option(
    '-s', '--sort',
    help='Sort detected regions according to their reading order.',
    is_flag=True,
    default=False,
)
def cli_predict(
    images: tuple[Path, ...],
    model: Path | None,
    output: Path | None,
    mapping: Path | None,
    device: str,
    threads: int,
    batch_size: int,
    compile_model: bool,
    precision: Precision,
    mode: PredictionMode,
    direction: TextDirection,
    sort: bool,
) -> None:
    """
    Run Kraken layout analysis (segmentation) on one or more images and output
    PAGE-XML files.

    \b
    Arguments: 
      IMAGES: One or more image paths. Use glob patterns in quotes to process 
              multiple files.
    """
    with Progress(
        BarColumn(bar_width=30),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        TextColumn('[progress.description]{task.description}'),
    ) as progress:
        load_task = progress.add_task('Initializing', total=None)
        try:
            predictor = Predictor(model, mapping, precision, device, threads, batch_size, compile_model)  
        except Exception as exc:
            raise click.ClickException(f'Could not initialize predictor: {exc}') from exc
        progress.remove_task(load_task)
        
        if output is not None:
            try:
                output.mkdir(exist_ok=True, parents=True)
            except OSError as exc:
                raise click.ClickException(f'Could not create output directory: {exc}') from exc
        
        task = progress.add_task('Processing images', total=len(images))
        for fp in images:
            progress.update(task, description='/'.join(fp.parts[-4:]))
            logger.info(f'Processing image: {fp}')
            try:
                result = predictor.predict(
                    image=fp, 
                    mode=mode,
                    text_direction=direction,
                    sort_regions=sort
                )
                out_dir = output if output is not None else fp.parent
                out = out_dir / (fp.name.split('.')[0] + '.xml')
                result.save(out)
            except Exception as exc:
                logger.error(
                    f'Cloud not segment image {fp.as_posix()}: {exc}', 
                    exc_info=logger.isEnabledFor(logging.DEBUG)
                )

            progress.advance(task)
        progress.update(task, description='Done')


@cli.command('train')
@click.help_option('--help')
def cli_train() -> None:
    pass


@cli.command('inspect')
@click.help_option('--help')
def cli_inspect() -> None:
    pass
