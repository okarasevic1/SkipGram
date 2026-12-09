import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns


def cosine_similiarity(v1:np.ndarray, v2:np.ndarray):

    product = np.dot(v1, v2)
    m1, m2 = np.linalg.norm(v1), np.linalg.norm(v2)
    similiarity = product / (m1 * m2)
    angle = np.rad2deg(np.arccos(similiarity))

    return angle


def pca_visulization(words:list, X:np.ndarray):

    pca_2 = PCA(n_components=2)
    pca_2.fit(X)
    pca2_x = pca_2.transform(X)

    word_pca_df = pd.DataFrame({
        'word': words, 
        'pca1': pca2_x[:, 0], 
        'pca2': pca2_x[:, 1], 
    })

    figure, ax = plt.subplots(figsize=(14,8))
    p1 = sns.scatterplot(data=word_pca_df, x='pca1', y='pca2', alpha=0.7, ax=ax, label='Words')

    for line in range(0,word_pca_df.shape[0]):
        p1.text(word_pca_df.iloc[line]['pca1']+0.01, word_pca_df.iloc[line]['pca2'],
        word_pca_df.iloc[line]['word'], horizontalalignment='left', 
        size='medium', color='black', weight='semibold')

    plt.legend()
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')

    plt.tight_layout()
    plt.show()
    plt.close()


def tsne_visualization(words:list, X:np.ndarray):

    tsne = TSNE(n_components=2, perplexity=10, max_iter=1000, random_state=42)
    X_tsne = tsne.fit_transform(X)

    word_tsne_df = pd.DataFrame({
        'word': words, 
        'tsne1': X_tsne[:, 0], 
        'tsne2': X_tsne[:, 1], 
    })


    figure, ax = plt.subplots(figsize=(14,8))
    p1 = sns.scatterplot(data=word_tsne_df, x='tsne1', y='tsne2', s=75, ax=ax, label='Words')

    for line in range(0,word_tsne_df.shape[0]):
        p1.text(word_tsne_df.iloc[line]['tsne1']+0.01, word_tsne_df.iloc[line]['tsne2'],
        word_tsne_df.iloc[line]['word'], horizontalalignment='left', 
        size='medium', color='black', weight='semibold')

    plt.legend()
    plt.xlabel('TSNE axis-1')
    plt.ylabel('TSNE axis-2')

    plt.tight_layout()
    plt.show()