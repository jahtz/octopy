# SPDX-License-Identifier: Apache-2.0
import json
import logging
from importlib.resources import files
from os import PathLike
from pathlib import Path
from typing import Literal

from kraken.configs import SegmentationInferenceConfig
from kraken.containers import BaselineLine, BBoxLine, Segmentation
from kraken.ketos.util import to_ptl_device
from kraken.tasks import SegmentationTaskModel
from PIL import Image
from pypxml import PageType, PageUtil, PageXML

logger = logging.getLogger(__name__)


# https://ocr-d.de/de/gt-guidelines/pagexml/pagecontent_xsd_Simple_Type_pc_ReadingDirectionSimpleType.html#ReadingDirectionSimpleType
DIRECTION_MAPPING = {
    'horizontal-lr': 'left-to-right',
    'horizontal-rl': 'right-to-left',
    'vertical-lr': 'bottom-to-top',
    'vertical-rl': 'top-to-bottom'
}
PredictionMode = Literal['LINE', 'REGION', 'ALL']
TextDirection = Literal['horizontal-lr', 'horizontal-rl', 'vertical-lr', 'vertical-rl']
Precision = Literal['transformer-engine', 'transformer-engine-float16', '16-true', '16-mixed', 'bf16-true', 'bf16-mixed', '32-true', '64-true']


class Predictor:
    """
    Implements image segmentation using Kraken.
    """
    
    def __init__(
        self,
        model: PathLike | str | None = None,
        mapping: PathLike | str | None = None,
        precision: Precision = '32-true',
        device: str = 'auto',
        threads: int = 1,
        batch_size: int = 1,
        compile: bool = False,
    ) -> None:
        """
        Initialize the Kraken segmentation predictor.
        Args:
            model: Path to a custom Kraken segmentation model. If None, the
                default Kraken blla model is loaded.
            mapping: Path to a JSON file defining the mapping between the
                segmentation model's region classes and PAGE-XML elements.
                If None, the default Octopy mapping is used. Each mapping entry
                must define a PAGE region (`region`), an optional element type
                (`type`), and optional custom attributes (`custom`).
            precision: Numerical precision used for model inference. Supported
                values are 'transformer-engine', 'transformer-engine-float16',
                '16-true', '16-mixed', 'bf16-true', 'bf16-mixed', '32-true',
                and '64-true'.
            device: Processing device used for inference, e.g. 'cpu', 'cuda:0',
                or 'auto' for automatic device selection.
            threads: Number of threads used for intra-op parallelisation.
            batch_size: Number of images processed in a single inference batch.
            compile: Whether to compile the model's forward pass using
                PyTorch compilation.
        Raises:
            TypeError: If the mapping argument is neither a path nor None.
            FileNotFoundError: If the specified mapping file does not exist.
            json.JSONDecodeError: If the mapping file contains invalid JSON.
        """
        logger.info('Initialize predictor')
        
        a, d = to_ptl_device(device)
        self.config = SegmentationInferenceConfig(
            precision=precision,
            accelerator=a,
            device=d,
            batch_size=batch_size,
            compile_config={} if compile else None,
            num_threads=threads
        )
                
        if mapping is None:
            mapping_file = files('octopy.resources').joinpath('mapping.json')
            with mapping_file.open('r', encoding='utf-8') as f:
                self.mapping = json.load(f)
        elif isinstance(mapping, (PathLike, str)):
            with open(mapping, encoding='utf-8') as f:
                self.mapping = json.load(f)
        else:
            raise TypeError('Mapping must be a filesystem path or None')
                
        logger.info('Loading segmentation model')
        self.model = SegmentationTaskModel.load_model(model)
    
    def _segmentation_to_page(
        self,
        result: Segmentation,
        creator: str,
        filename: str,
        width: int,
        height: int,
        mode: PredictionMode = 'ALL'
    ) -> PageXML:
        def pts(points: list[tuple[int, int]]) -> str:
            return ' '.join([f'{p[0]},{p[1]}' for p in points])
        
        page = PageXML(
            creator=creator,
            imageFilename=filename,
            imageWidth=width,
            imageHeight=height,
            readingDirection=DIRECTION_MAPPING.get(result.text_direction)
        )
        
        if mode == 'LINE':
            if not result.lines:
                return page
            
            region = page.create(PageType.TextRegion, type='paragraph', id='r1')
            region.create(
                PageType.Coords, 
                points=pts([(0, 0), (width, 0), (width, height), (0, height), (0, 0)])
            )
            
            for line_id, l in enumerate(result.lines, start=1):
                line = region.create(PageType.TextLine, id=f'r1_l{line_id}')
                if isinstance(l, BBoxLine) and (bbox := l.bbox):
                    xmin, ymin, xmax, ymax = bbox
                    line.create(
                        PageType.Coords,
                        points=pts([(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax), (xmin, ymin)])
                    )
                elif isinstance(l, BaselineLine):
                    if boundary := l.boundary:
                        line.create(PageType.Coords, points=pts(boundary))
                    if baseline := l.baseline:
                        line.create(PageType.Baseline, points=pts(baseline))
            return page

        if not result.regions:
            return page
        
        region_id = 1
        for region_class, regions in result.regions.items():
            if region_class not in self.mapping:
                logger.warning(f'No mapping for region class: {region_class}')
                continue
            for r in regions:
                region = page.create(
                    PageType[self.mapping[region_class]['region']],
                    type=self.mapping[region_class]['type'],
                    custom=self.mapping[region_class]['custom'],
                    id=f'r{region_id}'
                )
                region.create(PageType.Coords, points=pts(r.boundary))
                if mode == 'REGION' or not result.lines:
                    region_id += 1
                    continue
                
                line_id = 1
                for l in result.lines:
                    if l.regions is None or r.id not in l.regions:
                        continue
                    line = region.create(PageType.TextLine, id=f'r{region_id}_l{line_id}')
                    if isinstance(l, BBoxLine) and (bbox := l.bbox):
                        xmin, ymin, xmax, ymax = bbox
                        line.create(
                            PageType.Coords,
                            points=pts([(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax), (xmin, ymin)])
                        )
                    elif isinstance(l, BaselineLine):
                        if boundary := l.boundary:
                            line.create(PageType.Coords, points=pts(boundary))
                        if baseline := l.baseline:
                            line.create(PageType.Baseline, points=pts(baseline))
                    line_id += 1
                region_id += 1
        return page
    
    def predict(
        self, 
        image: Image.Image | PathLike | str, 
        mode: PredictionMode = 'ALL',
        filename: str | None = None,
        creator: str = 'octopy', 
        input_padding: int | tuple[int, int] | tuple[int, int, int, int] = 0,
        text_direction: TextDirection = 'horizontal-lr',
        sort_regions: bool = False
    ) -> PageXML:
        """
        Perform image segmentation and return the results as PAGE-XML.

        Runs Kraken inference on the supplied image using the configured
        model and inference settings. The resulting segmentation is converted
        into a PAGE-XML document.

        The prediction mode determines whether the output contains text lines,
        regions, or both. Optionally, the detected regions can be sorted
        according to their reading order.

        Args:
            image: Input image to segment.
            mode: Determines which segmentation elements are included:
                - 'LINE': Text lines only, grouped into a single full-page
                TextRegion.
                - 'REGION': Regions only, without text lines.
                - 'ALL': Regions and their associated text lines.
            filename: Overrides the imageFilename attribute in the PAGE-XML
                metadata. If None, the filename is derived from the input image.
            creator: Identifier of the software or application creating
                the PAGE-XML document. Defaults to 'octopy'.
            input_padding: Padding added around the input image before
                inference. Can be specified as a single integer, a pair of
                integers, or a four-element tuple.
            text_direction: Principal text direction used during segmentation.
                Supported values are:
                - 'horizontal-lr': Horizontal, left to right.
                - 'horizontal-rl': Horizontal, right to left.
                - 'vertical-lr': Vertical, left to right.
                - 'vertical-rl': Vertical, right to left.
            sort_regions: Whether to sort the detected regions according to
                their reading order. The sorting direction is derived from
                the specified text direction.
        Returns:
            A PAGE-XML document representing the segmentation results.
        """
        if isinstance(image, (PathLike, str)):
            image = Image.open(image)
        
        self.config.input_padding = input_padding
        self.config.text_direction = text_direction
        
        result: Segmentation = self.model.predict(image, self.config)
        
        
        if filename is None:
            parts: list[str] = Path(result.imagename).name.split('.')
            filename = f'{parts[0]}.{parts[-1]}'
        width, height = image.size
        page = self._segmentation_to_page(result, creator, filename, width, height, mode)
        
        if sort_regions:
            if text_direction == 'vertical-lr':
                direction = 'left-right'
            elif text_direction == 'vertical-rl':
                direction = 'right-left'
            else:
                direction = 'top-bottom'
            PageUtil.sort_regions(page, direction=direction, apply=False)
        return page
