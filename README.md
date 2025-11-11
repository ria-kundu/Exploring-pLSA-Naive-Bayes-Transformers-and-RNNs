# Exploring-pLSA-Naive-Bayes-Transformers-and-RNNs

In this notebook, I manually calculate the Probabilistic Latent Semantic Analysis (pLSA) on a toy dataset, create a Naive Bayes (NB) model to detect spam emails,  implemented Multi-Head Attention in PyTorch, and implemented a time series analysis of Yahoo Stock Prices for Apple using a Recurrent Neural Network (RNN) and a Autoregressive Model (AR).

## pLSA Calculation
In this section, I used the toy dataset and calculated the M-step for p(w | d) and p( z | d), showing the intermediary steps indicating the partial counts. I interpreted the results of my calculation and made inferences about the themes of the document. 

## Spam Detection using Logistic Regression and Naive Bayes
I examined a highly imbalanced dataset of spam and valid emails (UCI Spambase), comparing the performance of a discriminative model like Logistic Regression versus a generative model like Naive Bayes. I used the base models from the sklearn library and trained the models, tuning their hyperparameters and evaluated them by computing and interpreting their precision, recall, F1-score, ROC AUC, and plotted the ROC curve. Based on the performance of the models I inferred how class imbalance affects the performance of the two models respectively. 

## Implementing Transformers (Attention and Multi-Head Attention)
Attention is all you need! In this section I implemented the core components of a Transformer in PyTorch from scratch, focusing on attention and multi-head attention, using mathematical derviations of the model to shape the code instead of using existing libraries. 

## Time Series Seqeunce Prediction with RNNs vs AR:
I used data from yahoo finance to predict the adjusted closing prices for AAPL, starting with pre-processing the data by creating sliding window sequences. I then trained and tuned an Autoregressive model using teh statsmodel library and trained an LSTM-based regression, comparing the performance of the two and investigating why the AR model performed better than the LSTM (in terms of mean squared error (MSE)). 
