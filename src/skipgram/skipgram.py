import pandas as pd
import numpy as np
import pathlib
from util.data_loader import SGDataLoader
import logging
import joblib


class SkipGram:
    '''
        SkipGram was created for training and then text encoding 
        into Machine understandable format (numbers). 

        Training: the model learns the relationship between words using Negative Sampling;
        The text has been also subsampled to reduce the frequency of words such as: the, a, on, in, etc.;
    '''

    def __init__(self, vocab_size:int, n_emdedding_dim:int, context_window:int, learning_rate:float=1e-2):
        self.vocab_size = vocab_size
        self.emb_dim = n_emdedding_dim
        self.context_window = context_window
        self.path = pathlib.Path('/Users/okarasevic1/Documents/SkipGram/src/skipgram/model/skip_gram.pkl')

        self.parameters = self._parameters_initilization()
        self.learning_rate = learning_rate


    def _parameters_initilization(self):
        '''
            Normalized Xavier Weight Initialization: 
                :n: number of nodes in the next layer
                :m: number of nodes in the previous layer

                lower,upper = ±sqrt(6 / n+m)
                weights = lower + random_weights * (uppur - lower)
        '''

        if self.path.exists():
            parameters = joblib.load(self.path)
            print(f'Model was loaded from the file: {self.path.name}')
            return parameters

        # dictionary with parameters
        parameters = {}
        randomizer = np.random.default_rng()


        # initialization of input weights
        # l1_weigths = np.random.rand(self.vocab_size, self.emb_dim)
        bound = np.sqrt(6 / (self.vocab_size + self.emb_dim))
        # u_m_l = upper_b - lower_b
        # l1_weigths = lower_b + (l1_weigths * u_m_l)
        l1_weigths = randomizer.uniform(-bound, bound, size=(self.vocab_size, self.emb_dim))


        parameters['weights_l1'] = l1_weigths

        # initialization of output weights
        # l2_weigths = np.random.rand(self.emb_dim, self.vocab_size)
        l2_weigths = randomizer.uniform(-bound, bound, size=(self.emb_dim, self.vocab_size))

        parameters['weights_l2'] = l2_weigths

        return parameters


    def linear_model(self, x:np.ndarray, weigths:np.ndarray):
        z_vec = weigths * x
        return z_vec


    def sigmoid(self, z_vector:np.ndarray): 
        '''
            Sigmoid(z) = 1 / (1 + e(-z))
            Sigmoid(w_out.T * w_in) = 1 / (1 * e(-(w_out.T * w_in)))
        '''

        result = 1 / (1 + np.exp(-z_vector))
        return result


    def derivative_sigmoid(self, sigmoid:np.ndarray):
        '''
            Sigmoid(z)' = -e(-z) / (1 + e(-z))^2
            Sigmoid(z)' = Sigmoid(z)' * (1 - Sigmoid(z)')
        '''

        dAct = sigmoid * (1 - sigmoid)
        return dAct


    def LogLoss(self, y_true:np.ndarray, y_pred:np.ndarray):
        '''
            LogLoss = -1/N * ∑ y_n * log(ŷ_n) + (1 - y_n) * log(1 - ŷ_n)
            
            it can be represented as:
            NegtiveLogLoss = -1/N * (log(ŷ) + ∑ (K, k=1) log(1 - ŷ_n))
        '''

        N = len(y_true)
        
        discrete_loss = np.where(
            y_true == 1.0, 
            np.log(y_pred), 
            np.log(1 - y_pred)
        )
        loss = -(discrete_loss.sum() / N)

        return loss


    def dLogLoss(self, y_true, y_pred):
        '''
            Derivative of NegativeLogLoss:
                ∂NLL/∂ŷ_n = (-ln(ŷ_n))' = -1 / ŷ_n      if y_true = 1.0
                ∂NLL/∂ŷ_n = (-ln(1-ŷ_n)) = (1-ŷ_n)'/-(1-ŷ_n) = -1 / -(1-ŷ_n) = 1 / (1-ŷ_n)      if y_true = 0.0
        '''

        dloss = np.where(
            y_true == 1.0, 
            -1/y_pred, 
            1/(1-y_pred)
        )

        return dloss


    def forward(self, indexes:dict[str:int]):

        # first layer pass: takes one-hot encoded vector (unit-vector)
        # and returns the weights of the word
        cache = {
            'center_index': indexes['center'],
            'context_indexes': indexes['pairs']
        }

        W_in = self.parameters['weights_l1']
        W_out = self.parameters['weights_l2']

        h1 = W_in[indexes['center']]

        # second layer takes the h1-vector (weights of the center word)
        # and returns the result of W_out @ h1 which then goes into activation fucntion
        z1 = W_out[:, indexes['pairs']].T @ h1 
        cache['z_vec'] = z1

        y_pred = self.sigmoid(z1)
        cache['sigmoid'] = y_pred

        return y_pred, cache


    def backward_prop(self, y_true:np.ndarray, y_pred:np.ndarray, cache:dict): 
        '''
            Calculataion of partial derivatives for Gradient and then weights update
        '''

        W_in = self.parameters['weights_l1']
        W_out = self.parameters['weights_l2']

        # calculate loss derivative
        dLoss = self.dLogLoss(y_true, y_pred)

        # derivative of the sigmoid:
        dydz = self.derivative_sigmoid(cache['sigmoid'])

        # derivative of the weights 
        dzdw = W_in[cache['center_index']]

        dLdw_out = np.outer(dzdw, dLoss * dydz)

        # gradient for input weights
        dzdh = W_out[:, cache['context_indexes']]

        dLdw_in = dzdh @ (dLoss * dydz)

        # update weights
        self.parameters['weights_l2'][:, cache['context_indexes']] -= self.learning_rate * dLdw_out
        self.parameters['weights_l1'][cache['center_index']] -= self.learning_rate * dLdw_in

    
    def training(self, n_epochs, loader:SGDataLoader, vocab:list, ind_to_word:dict):

        logger = logging.getLogger(__name__)
        logging.basicConfig(filename='log_text.txt', encoding='utf-8', level=logging.DEBUG)
        logger.info('Start_training')

        words_training_count = {f'{v}':0 for v in vocab}

        for epoch in range(n_epochs):

            for row, target in loader:
                # center index
                center_ind = row[0] 

                words_training_count[ind_to_word[center_ind]] += 1

                context_indeces = row[1:]
                indexes = {
                    'center': center_ind,
                    'pairs': context_indeces
                }

                y_pred, caches = self.forward(indexes)
                loss = self.LogLoss(target, y_pred)

                self.backward_prop(target, y_pred, caches)

                if (epoch == 0) | (epoch % 250 == 0):
                    logger.info(f'\nEpoch: {epoch}')
                    word = ind_to_word[center_ind]
                    logger.info(f'Positive Loss {word}: {loss}')

        # save the state of the model:
        joblib.dump(self.parameters, self.path)
        logger.info(pd.DataFrame({'word':words_training_count.keys(), 'count': words_training_count.values()}))


