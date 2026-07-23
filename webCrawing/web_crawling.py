"""
Web crawling module for website content extraction as the training corpus of LDA topic model.

run `python -m webCrawing.web_crawling` to execute the web crawling.
"""

import os
import re
import requests
from bs4 import BeautifulSoup

from webCrawing.secret.crawler import get_urls, get_headers

class web_crawler:
    def __init__(self):
        self.urls = get_urls()
        self.HEADERS = get_headers()

        # save the crawled website contents
        self.folder_path = "data/corpus/website_contents/"
        os.makedirs(self.folder_path, exist_ok=True)


    def crawl(self, url):
        """
        Fetch a page and return its visible text.
        """

        try:
            print(" ========== 🔁 Crawling: ========== \n", url)
            response = requests.get(url, headers=self.HEADERS, timeout=15)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "lxml")

            for tag in soup(["script", "style"]):
                tag.decompose()

            text = soup.get_text(separator=" ")
            text = re.sub(r"\s+", " ", text)
            print(" ========== ✅ Finish Crawling ========== \n")
            return text

        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Error fetching {url}: {e}")
        

    def run_crawler(self):

        for url, description in self.urls:  # Test with the first URL only
            page_text = self.crawl(url)
            lines = page_text.replace('。', '。' + "\n").split('\n')

            for i, line in enumerate(lines):
                if line.strip():
                    with open(f"{self.folder_path}{description}_{i}.txt", "w", encoding="utf-8") as f:
                        f.write(line)


if __name__ == "__main__":
    crawler = web_crawler()
    crawler.run_crawler()