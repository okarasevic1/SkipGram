import pandas as pd
import numpy as np
from src.util.tokenizer import WordTokenizer, get_index_of_word
from src.util.data_loader import SGDataLoader
from src.skipgram.skipgram import SkipGram



import seaborn as sns
import matplotlib.pyplot as plt
from dotenv import load_dotenv
import os
from pathlib import Path
import time

load_dotenv()

# hyperparameters
EPOCHS = int(os.getenv('EPOCHS', 1000))
LR = float(os.getenv('LR', 1e-4))
WINDOW_SIZE = int(os.getenv('WINDOW_SIZE', 2))
BATCH_SIZE = int(os.getenv('BATCH_SIZE', 64))
NEGATIVE_K = int(os.getenv('NEGATIVE_PAIRS', 10))
EMBEDDING_DIM = int(os.getenv('EMBEDDING_DIM', 50))

# data
DATA_DIR = Path(os.getenv('DATA_DIR'))
if not DATA_DIR.exists():
    DATA_DIR.mkdir(parents=True, exist_ok=True)


if __name__ == '__main__':

    wt = WordTokenizer(file_path='/Users/okarasevic1/Documents/SkipGram/src/dataset/toy_corpus_text', context_window=WINDOW_SIZE)
    wt_sentences = wt.text_sentences()

    pairs_df = wt.training_pairs(wt_sentences)
    print(f'Training_pairs: {pairs_df.shape}')

    # get the most frequent words
    words_count_df = pd.DataFrame({
        'words': wt.word_count.keys(),
        'freq': wt.word_count.values()
    })

    words_count_df = words_count_df.sort_values(by=['freq'], ascending=False)
    most_frequent_words = words_count_df[40:150]['words'].tolist()

    most_frequent_ind_w = [get_index_of_word(wt.word_to_index, w) for w in most_frequent_words]

    # model
    loader = SGDataLoader(pairs_df, wt.word_to_index.values(), batch_size=BATCH_SIZE, negative_k=NEGATIVE_K)

    # if Path('/Users/okarasevic1/Documents/SkipGram/src/skipgram/model/ski_gram.pkl').exists():
    #     os.remove('/Users/okarasevic1/Documents/SkipGram/src/skipgram/model/ski_gram.pkl')

    sg = SkipGram(len(wt.vocab), n_emdedding_dim=EMBEDDING_DIM, context_window=WINDOW_SIZE, learning_rate=LR)
    
    # vizualisation before training
    # print('Visualization 1: ')
    # tsne_visualization(most_frequent_words, sg.parameters['weights_l1'][most_frequent_ind_w])

    start_tr = time.time()
    sg.training(
        EPOCHS, loader, 
        vocab=wt.vocab, ind_to_word=wt.index_to_word
    )
    end_tr = time.time()
    print(f'Training Time: \n{(end_tr - start_tr)}')

    # vizualisation after training
    # print('Visualization 2: ')
    # tsne_visualization(most_frequent_words, sg.parameters['weights_l1'][most_frequent_ind_w])
