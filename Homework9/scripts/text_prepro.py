import re
import collections
import torch
import unicodedata
import glob
import random
import json
import pandas as pd
from sklearn.model_selection import train_test_split




def load_mr_data(pos_file, neg_file):
    pos_text = list(open(pos_file, "r", encoding='latin-1').readlines()) # 긍정적인 review 읽어서 list 형태로 관리

    neg_text = list(open(neg_file, "r", encoding='latin-1').readlines()) # 부정적인 review 읽어서 list 형태로 관리

    positive_labels = [1 for _ in pos_text] # 긍정 review 개수만큼 ground_truth 생성
    negative_labels = [0 for _ in neg_text] # 부정 review 개수만큼 ground_truth 생성
    y = positive_labels + negative_labels

    x_final = pos_text + neg_text
    return [x_final, y]

x , y  = load_mr_data(r'../data/MR/rt-polarity.pos', r'../data/MR/rt-polarity.neg')
x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.2, random_state=42)

df = pd.DataFrame({'sentence': x_train, 'label': y_train})
print(df.head())
df.to_csv('../data/MR/mr_train.csv', index=False)

df = pd.DataFrame({'sentence': x_val, 'label': y_val})
print(df.head())
df.to_csv('../data/MR/mr_dev.csv', index=False)

x_test , y_test = load_mr_data(r'../data/MR/rt-polarity_test.pos', r'../data/MR/rt-polarity_test.neg')
df = pd.DataFrame({'sentence': x_test, 'label': y_test})
print(df.head())
df.to_csv('../data/MR/mr_test.csv', index=False)