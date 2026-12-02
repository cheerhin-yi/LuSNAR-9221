# -*- coding: utf-8 -*-
"""LuSNAR stock dataset for the MMSeg 1.2.2 reference reproduction.

Reads the pair list produced by the paper-split assets (color<TAB>label per line,
absolute paths), 5 classes, reduce_zero_label=False. Moon_3/5/7 never appear in the
train list.

IMPORTANT (2026-11-24): the official LuSNAR label PNGs are palette files whose
palette order is regolith, crater, rock, mountain, sky, i.e. palette index 1 is the
CRATER colour and index 2 is the ROCK colour, while the official class ids are
regolith=0, rock=1, crater=2. `LoadAnnotations` reads palette *indices*, not RGB
colours, so feeding the raw official labels to MMSeg silently swaps rock and crater.
The pair list used here (`lists/train_scenes_idx.txt`) therefore points at
`labels_idx/`, pre-converted to official class ids. The portable trainer reads RGB
colours (`rgb_label_to_index`) and was never affected.
"""
from mmseg.registry import DATASETS
from mmseg.datasets.basesegdataset import BaseSegDataset

CLASSES = ('regolith', 'rock', 'crater', 'mountain', 'sky')
PALETTE = [[230, 230, 230], [94, 94, 94], [211, 141, 43], [84, 105, 174], [250, 250, 250]]


@DATASETS.register_module()
class LuSNARStockDataset(BaseSegDataset):
    METAINFO = dict(classes=CLASSES, palette=PALETTE)

    def __init__(self, pair_list, *args, **kwargs):
        self.pair_list = pair_list
        super().__init__(**kwargs)

    def load_data_list(self):
        items = []
        with open(self.pair_list, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                img, ann = line.split('\t')
                items.append(dict(
                    img_path=img,
                    seg_map_path=ann,
                    label_map=self.label_map,
                    reduce_zero_label=self.reduce_zero_label,
                    seg_fields=[]))
        return items
