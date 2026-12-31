"""
CREvaluator sampler of the ERDA baseline for few-shot continual relation extraction, proposed by

https://github.com/qcwthu/Continual_Fewshot_Relation_Learning/blob/master/dataprocess.py


Continual Few-shot Relation Learning via Embedding Space Regularization and Data Augmentation (Qin and Joty, ACL 2022)


Adapted from code under the MIT License, Copyright (c) 2022 qcw.
"""


import json
import random
import unicodedata
from configparser import ConfigParser
from pathlib import Path
from types import SimpleNamespace

import numpy as np

DEFAULT_CONFIG = Path(__file__).with_name('erda_config.ini')


def load_config(path=DEFAULT_CONFIG):
    '''
    :param path: an .ini file
    :return: the settings of all sections as attributes, with numbers converted to int or float
    '''
    parser = ConfigParser()
    with open(path, 'r', encoding='utf-8') as f:
        parser.read_file(f)

    def convert(value):
        for cast in (int, float):
            try:
                return cast(value)
            except ValueError:
                pass
        return value

    return SimpleNamespace(**{key: convert(value)
                              for section in parser.sections()
                              for key, value in parser[section].items()})


class WordTokenizer(object):
    """Splits text on whitespace and looks the lowercased words up in a GloVe vocabulary."""

    def __init__(self, vocab):
        '''
        :param vocab: mapping from words to ids, containing "[UNK]"
        '''
        self.vocab = vocab

    def tokenize(self, text):
        chars = []
        for char in text:
            category = unicodedata.category(char)
            if char in ' \t\n\r' or category == 'Zs':
                chars.append(' ')
            elif char == '\ufffd' or category.startswith('C'):
                continue
            elif self._is_cjk(ord(char)):
                chars.append(' ' + char + ' ')
            else:
                chars.append(char)
        return ''.join(chars).split()

    def convert_tokens_to_ids(self, tokens, max_seq_length=None, blank_id=0, unk_id=1):
        ids = [self.vocab.get(token.lower(), unk_id) for token in tokens]
        if max_seq_length is not None:
            ids = ids[:max_seq_length] + [blank_id] * (max_seq_length - len(ids))
        return ids

    @staticmethod
    def _is_cjk(cp):
        ranges = ((0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0x20000, 0x2A6DF), (0x2A700, 0x2B73F),
                  (0x2B740, 0x2B81F), (0x2B820, 0x2CEAF), (0xF900, 0xFAFF), (0x2F800, 0x2FA1F))
        return any(low <= cp <= high for low, high in ranges)


class data_sampler(object):
    """
    ERDA sampler: reads the data of one few-shot run. Iterating it yields one task at a time.

    A sample is a list: [relation id, negative candidate ids, token ids, head token ids,
    head positions, tail token ids, tail positions, head Wikidata id, tail Wikidata id,
    raw text, length, type label (1 for a positive sample)].
    """

    def __init__(self, config=None, tokenizer=None, seed=None, blank_padding=False):
        '''
        :param config: path to an .ini file or an object with the settings as attributes;
                       defaults to erda_config.ini next to this module
        :param tokenizer: word-level tokenizer with tokenize, convert_tokens_to_ids and vocab;
                          the entity positions in the data count words, so subword tokenizers
                          such as BERT's do not fit. Defaults to WordTokenizer on word2id_file
        :param seed: random seed of the task order; defaults to the seed in the config
        :param blank_padding: pad the token ids to max_length
        '''
        if config is None:
            config = DEFAULT_CONFIG
        if isinstance(config, (str, Path)):
            config = load_config(config)
        self.config = config

        if tokenizer is None:
            with open(self.config.word2id_file, 'r', encoding='utf-8') as f:
                tokenizer = WordTokenizer(json.load(f))
        self.tokenizer = tokenizer
        self.max_length = self.config.max_length
        self.blank_padding = blank_padding
        self.seed = seed if seed is not None else getattr(self.config, 'seed', None)

        # read train, valid and test data
        self.training_data = self._gen_data(self.config.training_file)
        self.valid_data = self._gen_data(self.config.valid_file)
        self.test_data = self._gen_data(self.config.test_file)

        # read relation data; id 0 is a placeholder, so the ids in the data start at 1
        self.id2rel = self._read_relations(self.config.relation_file)
        self.id2rel_pattern = {i: self._relation_pattern(i, name) for i, name in self.id2rel.items()}

        # group the relations into one cluster per task
        self.num_clusters = self.config.num_clusters
        rel_index = np.load(self.config.rel_index_file)
        rel_cluster_label = np.load(self.config.rel_cluster_label)
        rel_feature = np.load(self.config.rel_feature_file)
        self.cluster_labels = {}
        self.rel_features = {}
        for index, rel in enumerate(rel_index):
            self.cluster_labels[rel] = rel_cluster_label[index]
            self.rel_features[rel] = rel_feature[index]

        self.splited_training_data = self._split_data(self.training_data)
        self.splited_valid_data = self._split_data(self.valid_data)
        self.splited_test_data = self._split_data(self.test_data)

    def set_seed(self, seed):
        self.seed = seed

    def __iter__(self):
        return sequence_data_sampler(self, self.seed)

    def __len__(self):
        return self.num_clusters

    def _split_data(self, data_set):
        splited_data = [[] for _ in range(self.num_clusters)]
        for data in data_set:
            splited_data[self.cluster_labels[data[0]]].append(data)
        return splited_data

    def _gen_data(self, file):
        '''
        :param file: tab-separated sample file
        :return: the samples as lists
        '''
        samples = []
        with open(file, 'r', encoding='utf-8') as f:
            for line in f:
                items = line.strip().split('\t')
                if not items[0] or items[1] == 'noNegativeAnswer':
                    continue
                relation = int(items[0])
                candidates = [int(ix) for ix in items[1].split()]
                text = items[2]
                head_positions = [int(ix) for ix in items[4].split()]
                tail_positions = [int(ix) for ix in items[6].split()]
                tokens, length = self._encode(text)
                head = self._encode_entity(items[3], head_positions)
                tail = self._encode_entity(items[5], tail_positions)
                samples.append([relation, candidates, tokens, head, head_positions, tail,
                                tail_positions, items[7], items[8], text, length, 1])
        return samples

    def _encode(self, text):
        tokens = self.tokenizer.tokenize(text)
        length = min(len(tokens), self.max_length)
        unk_id = self.tokenizer.vocab['[UNK]']
        if self.blank_padding:
            ids = self.tokenizer.convert_tokens_to_ids(tokens, self.max_length,
                                                       self.tokenizer.vocab['[PAD]'], unk_id)
        else:
            ids = self.tokenizer.convert_tokens_to_ids(tokens, unk_id=unk_id)
        return ids[:self.max_length], length

    def _encode_entity(self, entity, positions):
        tokens = self.tokenizer.tokenize(entity)
        if len(tokens) != len(positions):
            raise ValueError('entity %r has %d tokens but %d positions; use a word-level tokenizer'
                             % (entity, len(tokens), len(positions)))
        return self.tokenizer.convert_tokens_to_ids(tokens, unk_id=self.tokenizer.vocab['[UNK]'])

    def _relation_pattern(self, i, name):
        '''A relation name in the form of a sample, with placeholder entities and type label 0.'''
        tokens, length = self._encode(name)
        return (i, [i], tokens, [554, 555], [0, 1], [665, 666], [3, 4],
                'fheadid', 'ftailid', name, length, 0)

    def _read_relations(self, file):
        '''
        :param file: relation file with one name per line
        :return: a mapping from ids to relation names
        '''
        id2rel = {0: 'fill fill fill'}
        with open(file, 'r', encoding='utf-8') as f:
            for line in f:
                id2rel[len(id2rel)] = line.rstrip('\n')
        return id2rel


class sequence_data_sampler(object):
    """
    Iterates over the tasks of a data_sampler. The last cluster is the base task and
    comes first; the order of the other clusters depends on the seed.

    Each step returns (training data, validation data, test data of every task so far,
    all test data, ids of the seen relations, ids of the current relations).
    """

    def __init__(self, data_sampler, seed=None):
        self.data_sampler = data_sampler
        self.batch = 0
        self.len = data_sampler.num_clusters

        order = list(range(self.len - 1))
        random.Random(seed).shuffle(order)
        self.shuffle_index = np.insert(np.argsort(order), 0, self.len - 1)

        self.seen_relations = []
        self.history_test_data = []

    def __iter__(self):
        return self

    def __next__(self):
        if self.batch == self.len:
            raise StopIteration()
        index = self.shuffle_index[self.batch]
        self.batch += 1

        training_data = self.data_sampler.splited_training_data[index]
        current_relations = list(dict.fromkeys(data[0] for data in training_data))
        self.seen_relations.extend(r for r in current_relations if r not in self.seen_relations)

        self.history_test_data.append(self.data_sampler.splited_test_data[index])

        cur_training_data = self._remove_unseen_relations(training_data)
        cur_valid_data = self._remove_unseen_relations(self.data_sampler.splited_valid_data[index])
        cur_test_data = [self._remove_unseen_relations(data) for data in self.history_test_data]

        return (cur_training_data, cur_valid_data, cur_test_data, self.data_sampler.test_data,
                self.seen_relations, current_relations)

    def __len__(self):
        return self.len

    def _remove_unseen_relations(self, dataset):
        '''Restricts the negative candidates of every sample to the relations seen so far.'''
        cleaned_data = []
        for data in dataset:
            neg_cands = [cand for cand in data[1] if cand in self.seen_relations and cand != data[0]]
            if not neg_cands:
                # without a seen candidate, FewRel and TACRED keep the last two candidates
                if self.data_sampler.config.task_name not in ('FewRel', 'TacRed'):
                    continue
                neg_cands = data[1][-2:]
            cleaned_data.append([data[0], neg_cands] + data[2:])
        return cleaned_data
