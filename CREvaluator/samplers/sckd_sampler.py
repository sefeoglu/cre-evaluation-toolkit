"""
CREvaluator sampler of the SCKD baseline for few-shot continual relation extraction, proposed by

Serial Contrastive Knowledge Distillation for Continual Few-shot Relation Extraction (Wang et al., Findings of ACL 2023)


Written for CREvaluator to yield the same tasks and samples as the sampler in
https://github.com/nju-websoft/SCKD (GPL-3.0); no code is copied from it.
"""


import random
from pathlib import Path

import numpy as np
from transformers import BertTokenizer

from CREvaluator.samplers.erda_sampler import load_config

DEFAULT_CONFIG = Path(__file__).with_name('sckd_config.ini')

ENTITY_MARKERS = ['[E11]', '[E12]', '[E21]', '[E22]']


class data_sampler(object):
    """
    Reads the data of one few-shot run. Iterating it yields one task at a time.

    A sample is a dict with relation (the relation id, starting at 0), neg_labels (the
    candidate ids) and tokens (BERT token ids with the entities marked).
    """

    def __init__(self, config=None, seed=None, tokenizer=None):
        '''
        :param config: path to an .ini file or an object with the settings as attributes;
                       defaults to sckd_config.ini next to this module
        :param seed: random seed of the task order; defaults to the seed in the config
        :param tokenizer: BERT tokenizer that has the entity markers as special tokens;
                          defaults to the one at bert_path
        '''
        if config is None:
            config = DEFAULT_CONFIG
        if isinstance(config, (str, Path)):
            config = load_config(config)
        self.config = config

        if tokenizer is None:
            tokenizer = BertTokenizer.from_pretrained(self.config.bert_path,
                                                      additional_special_tokens=ENTITY_MARKERS)
        self.tokenizer = tokenizer

        with open(self.config.relation_file, 'r', encoding='utf-8') as f:
            self.id2rel = [line.strip() for line in f]
        self.rel2id = {name: i for i, name in enumerate(self.id2rel)}

        # token ids of every sample read, in the order training, validation, test
        self.id2sent = {}
        self.training_data = self._read_data(self.config.training_file)
        self.valid_data = self._read_data(self.config.valid_file)
        self.test_data = self._read_data(self.config.test_file)

        # group the relations into one cluster per task; the files number relations from 1
        self.task_length = self.config.num_clusters
        self.cluster_to_labels = {}
        for rel, cluster in zip(np.load(self.config.rel_index_file),
                                np.load(self.config.rel_cluster_label)):
            self.cluster_to_labels.setdefault(cluster, []).append(rel - 1)

        self.seed = seed if seed is not None else getattr(self.config, 'seed', None)
        rng = random.Random(self.seed)
        if self.seed is not None:
            # the original draws one order when it seeds and uses the next one
            self._task_order(rng)
        self.shuffle_index = self._task_order(rng)

        self.batch = 0
        self.seen_relations = []
        self.history_test_data = {}

    def set_seed(self, seed):
        '''
        Draws a new task order. As in the original, this is the first order of the seed,
        which differs from the one of data_sampler(seed=seed).
        '''
        self.seed = seed
        self.shuffle_index = self._task_order(random.Random(seed))

    def get_id2sent(self):
        return self.id2sent

    def __len__(self):
        return self.task_length

    def __iter__(self):
        return self

    def __next__(self):
        if self.batch == self.task_length:
            raise StopIteration()
        ids = self.cluster_to_labels[self.shuffle_index[self.batch]]
        self.batch += 1

        current_relations = [self.id2rel[i] for i in ids]
        training, valid, test = [{self.id2rel[i]: data[i] for i in ids}
                                 for data in (self.training_data, self.valid_data, self.test_data)]
        self.seen_relations.extend(current_relations)
        self.history_test_data.update(test)

        return training, valid, test, current_relations, self.history_test_data, self.seen_relations

    def _task_order(self, rng):
        '''The last cluster is the base task and comes first.'''
        order = list(range(self.task_length - 1))
        rng.shuffle(order)
        return np.insert(np.argsort(order), 0, self.task_length - 1)

    def _read_data(self, file):
        '''
        :param file: tab-separated sample file
        :return: a list of samples for every relation id
        '''
        data = [[] for _ in self.id2rel]
        with open(file, 'r', encoding='utf-8') as f:
            for line in f:
                items = line.strip().split('\t')
                if not items[0] or items[1] == 'noNegativeAnswer':
                    continue
                text = self._mark_entities(items[2], items[3], items[4], items[5], items[6])
                sample = {
                    'relation': int(items[0]) - 1,
                    'neg_labels': [int(ix) - 1 for ix in items[1].split()],
                    'tokens': self.tokenizer.encode(text, padding='max_length', truncation=True,
                                                    max_length=self.config.max_length),
                }
                self.id2sent[len(self.id2sent)] = sample['tokens']
                data[sample['relation']].append(sample)
        return data

    @staticmethod
    def _mark_entities(text, head, head_positions, tail, tail_positions):
        '''Replaces the words at the entity positions with the marked entity names.'''
        words = text.split(' ')
        spans = []
        for positions, name, opening, closing in ((head_positions, head, '[E11]', '[E12]'),
                                                  (tail_positions, tail, '[E21]', '[E22]')):
            ids = [int(ix) for ix in positions.split()]
            spans.append((ids[0], ids[-1], [opening, name, closing]))
        first, second = sorted(spans, key=lambda span: span[0])
        return ' '.join(words[:first[0]] + first[2] + words[first[1] + 1:second[0]]
                        + second[2] + words[second[1] + 1:])
