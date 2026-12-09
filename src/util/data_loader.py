import numpy as np
import pandas as pd


class SGDataLoader:
	
	def __init__(self, words_df:pd.DataFrame, indexes:list, batch_size:int=64, negative_k:int=5, ):
		self.words_df = words_df
		self.batch_size = batch_size
		self.k = negative_k
		self.indexes = indexes
		self.randomizer = np.random.default_rng()

		self.emb_words_pairs = np.array([
			words_df['encoded_center'].to_numpy(), words_df['encoded_context'].to_numpy()
		]).T

		(self.df_ss_rate, self.pairs_freq) = self.freq_probabiltiy()


	def freq_probabiltiy(self, tol=1e-3):
		'''
			Based on frequency of the word in a text 
			the function calculates a subsample rate for each word.
		'''

		# calculate frequency and calculate sub-sample rate
		pairs_freq = self.words_df['encoded_center'].value_counts(normalize=True)
		pairs_freq = pd.DataFrame(pairs_freq)

		pairs_freq['sub_sample_r'] = (
			(pairs_freq['proportion'] - tol / pairs_freq['proportion']) - 
			(tol / pairs_freq['proportion'])
		)

		# join on encoded_center to the main dataFrame
		df_ss_rate = self.words_df.join(pairs_freq, on='encoded_center', how='left')

		return df_ss_rate, pairs_freq


	def test_fn(self, indexes:list, positive_pair:int):
		sub_list = [i for i in indexes if i != positive_pair]
		self.randomizer.shuffle(sub_list)
		return sub_list


	def negative_pairs(self, positive_pairs:np.ndarray):
		'''
			Selects k-negative pairs for each word individually 
		'''

		full_nn_matrix = np.zeros(
			(positive_pairs.shape[0], positive_pairs.shape[1]+self.k), dtype=np.int32
		)

		for ind, pos_row in enumerate(positive_pairs):

			# remove positive pair
			normal_rand = np.random.normal(size=(self.pairs_freq.shape[0]))
			bool_arr = np.where(
				self.pairs_freq['sub_sample_r'] < normal_rand,
				True, 
				False
			)

			negative_words = self.pairs_freq[bool_arr].index.tolist()
			if pos_row[1] in negative_words:
				negative_words.remove(pos_row[1])

			# create matrix
			full_nn_matrix[ind, :2] = pos_row
			full_nn_matrix[ind, 2:] = np.random.choice(negative_words, size=self.k)

		# batch_df['pairs'] = batch_df.apply(
		# 	lambda row: [row['encoded_context']] +
		# 		self.test_fn(self.indexes, row['encoded_context'])[:self.k], 
		# 	axis=1
		# )

		# batch_df['target_vector'] = batch_df.apply(
		# 	lambda row:
		# 		[0 if (i != row['encoded_context']) | (i == row['encoded_center']) else 1 for i in row['pairs']],
		# 	axis=1
		# )

		return full_nn_matrix


	def pairs_subsample(self):
		'''
			Words with bigger probability than 
			random numbers with normal prob-distribution are filtered out 
			before epoch

			Returns a matrix with shape (n, 2); 
				where 1st column is a index of center word
				and 2nd column is a index of the context word
		'''

		sub_df = self.df_ss_rate.copy()
		sub_df['rand_prob'] = np.random.normal(size=sub_df.shape[0])
		subsampled_bool_arr = np.where(sub_df['rand_prob'] > sub_df['sub_sample_r'], True, False)

		return self.emb_words_pairs[subsampled_bool_arr]


	def __iter__(self):

		# subsample the pairs before training of the single epoch
		sub_sampled_pairs_matrix = self.pairs_subsample()

		shuffled_indexes = np.arange(sub_sampled_pairs_matrix.shape[0])
		self.randomizer.shuffle(shuffled_indexes)
		shuffled_words_m = sub_sampled_pairs_matrix[shuffled_indexes]

		_batch_words_matrix = shuffled_words_m[:self.batch_size]
		self.current_iter = _batch_words_matrix.shape[0]

		self.batch_words_matrix = self.negative_pairs(_batch_words_matrix)

		return self

	
	def __next__(self):

		if self.current_iter == -1:
			raise StopIteration

		self.current_iter -= 1
		
		target_vector = np.zeros(self.k+1, dtype=np.int8)
		iter_row = self.batch_words_matrix[self.current_iter]
		if iter_row[0] != iter_row[1]:
			target_vector[0] = 1

		return (self.batch_words_matrix[self.current_iter], target_vector)


	def __len__(self):
		return self.batch_size