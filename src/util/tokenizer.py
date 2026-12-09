import os
import pandas as pd
import numpy as np
import string
import time
import re


class WordTokenizer:

    def __init__(self, file_path:str, context_window:int=2):
        self.f_path = file_path
        self.context_window = context_window
        self.counter = Counter(self.f_path, 5)
        self.list_of_words = self.counter.list_of_words()
        
        word_count, vocab, sample_rate, dropped_words = self.counter.count_words(self.list_of_words)
        self.word_count = word_count
        self.vocab = vocab
        self.sample_rate = sample_rate
        self.dropped_words = dropped_words
        
        index_to_word, word_to_index = self.counter.indexing_words(self.vocab)
        self.index_to_word = index_to_word
        self.word_to_index = word_to_index

    
    def text_sentences(self):

        # read_file
        with open(self.f_path, mode='r') as f:
            text = f.read()

        text = text.lower()

        # separate each sentense into words and then append each word into list
        pattern_eos = r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\?|\!)\s'
        sentences = re.split(pattern_eos, text)

        return sentences


    def encode_sentence(self, sentence:str):
        words = sentence.lower().strip().split()
        ind_of_words = []

        for w in words:
            try: 
                ind_of_words.append(self.word_to_index[w])
            except KeyError as e:
                print(e)
                ind_of_words.append(-1)

        return ind_of_words


    def encode_word(self, word:str): 
        word = word.lower().strip()
        ind_of_word = self.word_to_index[word]
        
        return ind_of_word


    def training_pairs(self, sentences:list[str]):

        # one-to-one lists with context word and center
        center_word_list = []
        context_word_list = []
        position_context_w_list = []

        total_words = 0
        remained_total_words = 0

        for sentence in sentences:
           words = sentence.lower().strip().split()
           clean_words = [w.strip('\n').strip(string.punctuation) for w in words]
           total_words += len(clean_words)

           if len(clean_words) == 0:
               continue

           # subsample current sentence: 
           clean_words = [w for w in clean_words if w not in self.dropped_words]
           
           # subsample sentences
           clean_words = [w for w in clean_words if np.random.normal() > self.sample_rate[w]]
           remained_total_words += len(clean_words)

           for pos, center_word in enumerate(clean_words):

                for out_context_ind in range(-self.context_window, self.context_window+1):

                    if out_context_ind == 0:
                        center_word_list.append(center_word)
                        context_word_list.append(center_word)
                        position_context_w_list.append(
                            f'c-{abs(out_context_ind)}' if out_context_ind < 0 else f'c+{abs(out_context_ind)}'
                        )
                        continue

                    context_pos = pos + out_context_ind
                    if context_pos in (-2, -1):
                        continue

                    try:
                        context_word = clean_words[context_pos]
                        center_word_list.append(center_word)
                        context_word_list.append(context_word)
                        position_context_w_list.append(
                            f'c-{abs(out_context_ind)}' if out_context_ind < 0 else f'c+{abs(out_context_ind)}'
                        )

                    except IndexError:
                        continue
                        

        if len(center_word_list) != len(context_word_list):
            raise ValueError('The size of the lists with words does not equal does not match')

        words_w_context_df = pd.DataFrame({
            'center_word': center_word_list,
            'context': context_word_list,
            'position': position_context_w_list
        })

        words_w_context_df = words_w_context_df.dropna()

        words_w_context_df['encoded_center'] = words_w_context_df.apply(
            lambda row: get_index_of_word(self.word_to_index, row['center_word']),
            axis=1
        )

        words_w_context_df['encoded_context'] = words_w_context_df.apply(
            lambda row: get_index_of_word(self.word_to_index, row['context']),
            axis=1
        )

        print(f'Was given {total_words} total words')
        print(f'{remained_total_words} words remains in training')

        return words_w_context_df


    def decode_text(self, ind_arr:list[int]):
        pass


class Counter:

    def __init__(self, file_path:str, treshold:int, special_token:str='False'):
        self.f_path = file_path
        self.treshold = treshold

    
    def list_of_words(self):
        punctuantion = string.punctuation

        # separate each line into words and then append each word into list
        list_of_words = []

        with open(self.f_path, mode='r') as f:
            lines = f.readlines()

        for line in lines:
            words_in_sentence = line.lower().strip().split()
            words_cleaned = [
                word.strip(punctuantion).strip() 
                for word in words_in_sentence
            ]

            list_of_words.extend(words_cleaned)

        print(f'List length: {len(list_of_words)}')
        return list_of_words


    def count_words(self, list_of_words:list[str]):

        # get unique words from the list
        df = pd.DataFrame({'words' : list_of_words})

        num_words = df.shape[0]

        pandas_time_start = time.time()

        values = df['words'].value_counts()
        treshold = np.where(values > self.treshold, True, False)

        remained_values = values[treshold]
        num_words = remained_values.sum()
        df_dict = remained_values.to_dict()
        unique_words = remained_values.index.to_list()

        # calculate the sub_sample rate
        t = 1e-3
        f = remained_values / num_words
        sample_rate = ((f-t)/f) - (t/f)

        dropped_words = values[~treshold].index.to_list()
        print(f'Number of words to drop is: {len(dropped_words)}')

        pandas_time_end = time.time()

        print(f'Pandas Execution Time: {pandas_time_end - pandas_time_start}')

        return df_dict, unique_words, sample_rate, dropped_words


    def indexing_words(self, vocab:list[str]):

        # create dictionary with word:index for decoding
        index_to_word = pd.DataFrame({'words' : vocab})['words'].to_dict()
        # swap keys with values for encoding
        word_to_index = dict(zip(index_to_word.values(), index_to_word.keys()))

        return index_to_word, word_to_index


def get_index_of_word(wi:dict, word:str):

    try:
        result = wi[word]
        return result
    except KeyError:
        return -1
        