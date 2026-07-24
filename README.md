## Project Overview
Hello! I'm YuChen.
This project aims to follow the [Gong et al. (2018)](https://www.jstor.org/stable/26635054) to examine the association between keyword ambiguity and average CTR.

### Dataset
This project needs keyword performance dataset (Sponsored Search Advertising, SSA), including:
1. Keyword (bid in SSA)
2. Clicks
3. Impressions
4. **Average Click-Through Rate (CTR)** which is calculated by total clicks / total impressioins.
5. **Topic Entropy** which is quantified by Latent Dirichlet allocation (LDA) topic model to measure the keyword ambiguity.
6. **Keyword Length** which is quantified by how many words including in the keyword.

## Prerequisites
- python: `3.13.12`

## Installation
- `pip install -r requirements.txt`

## Configuration
No .env file needed in this repo.

## Quick Start
1. run `python -m webCrawing.web_crawling` to execute the web crawling and recieve the training corpus.
2. run `python -m ambiguityModel.LDA_model` to train the LDA model and get the keyword mapper.
    - keyword
    - keyword length
    - topic entropy
3. run `python main.py` to execute the script and get the regression result.

## Future Work
1. Because the measurement of lda topic model is followed by the literature, this project will try other language model to quantify the keyword ambiguity.
    - ex1: BERT

