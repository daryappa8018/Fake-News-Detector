<div align="center">

# 📰 Fake News Detector

**Classifies news articles as fake or real using TF-IDF features and four ML classifiers, and lets you test any article you paste in.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white)
[![Last commit](https://img.shields.io/github/last-commit/daryappa8018/Fake-News-Detector)](https://github.com/daryappa8018/Fake-News-Detector/commits)
[![Stars](https://img.shields.io/github/stars/daryappa8018/Fake-News-Detector?style=social)](https://github.com/daryappa8018/Fake-News-Detector)

[Notebook](FinalProjectIIT_Jammu.ipynb) · [Report Bug](https://github.com/daryappa8018/Fake-News-Detector/issues) · [Request Feature](https://github.com/daryappa8018/Fake-News-Detector/issues)

</div>

---

## Table of Contents

- [About](#about)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Project Structure](#project-structure)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [FAQ](#faq)
- [Contact](#contact)
- [Acknowledgements](#acknowledgements)

---

## About

Misinformation spreads faster than people can fact-check it. This project builds a text-classification pipeline that labels an article as **Fake News** or **Real News** from its content alone.

About 45,000 labelled articles are cleaned, vectorised with TF-IDF and used to train four classifiers side by side. The last 10 articles of each class are held back so you can check the models on text they have never seen.

## Features

- ✅ **Text cleaning**: lowercasing and removal of URLs, HTML tags, punctuation, brackets and numbers
- ✅ **TF-IDF vectorisation** of article text
- ✅ **Four classifiers compared**: Logistic Regression, Decision Tree, Gradient Boosting, Random Forest
- ✅ **Classification reports**: precision, recall and F1 for every model
- ✅ **Manual testing**: paste any article and see each model's verdict

## Tech Stack

| Layer          | Technology                           |
|----------------|--------------------------------------|
| Language       | Python                               |
| Data           | Pandas, NumPy                        |
| NLP / features | Regex cleaning, TF-IDF (scikit-learn)|
| Models         | scikit-learn                         |
| Visualization  | Matplotlib, Seaborn                  |
| Environment    | Jupyter Notebook                     |

## Getting Started

### Prerequisites

- [Python >= 3.10](https://www.python.org/)
- About 110 MB of free disk space (the two CSV datasets are included in the repo)

### Installation

1. **Clone the repo**
   ```bash
   git clone https://github.com/daryappa8018/Fake-News-Detector.git
   cd Fake-News-Detector
   ```

2. **Install dependencies**
   ```bash
   pip install pandas numpy seaborn matplotlib scikit-learn jupyter
   ```

3. **Open the notebook**
   ```bash
   jupyter notebook FinalProjectIIT_Jammu.ipynb
   ```

## Usage

Run all cells to train and evaluate the models. Then test your own text:

```python
test_custom_news("""
WASHINGTON (Reuters) - The Senate on Tuesday passed a bill to ...
""")
# -> prediction from each of the four models: "Fake News" / "Not Fake News"
```

## Results

Accuracy on the 25% test split (11,220 articles):

| Model               | Accuracy |
|---------------------|----------|
| Logistic Regression | 0.99     |
| Decision Tree       | 1.00     |
| Gradient Boosting   | 0.99     |
| Random Forest       | 0.99     |

See the FAQ for why scores this high should be read with care.

## Project Structure

```
Fake-News-Detector/
├── FinalProjectIIT_Jammu.ipynb   # full pipeline: load → clean → TF-IDF → train → evaluate → test
├── Fake.csv                      # fake articles (title, text, subject, date)
├── True.csv                      # real articles (title, text, subject, date)
└── README.md
```

## Roadmap

- [x] Cleaning, TF-IDF and four-model comparison
- [x] Manual testing on unseen articles
- [ ] Remove source giveaways (e.g. "(Reuters)") and re-evaluate on a different dataset
- [ ] Word embeddings and transformer models (e.g. DistilBERT)
- [ ] Web app for real-time checks (Streamlit / Flask)

## Contributing

Contributions are welcome! 🎉

1. Fork the project
2. Create your feature branch: `git checkout -b feature/amazing-feature`
3. Commit your changes: `git commit -m "feat: add amazing feature"`
4. Push to the branch: `git push origin feature/amazing-feature`
5. Open a Pull Request

## FAQ

**Why is accuracy almost 100%?**
In this dataset, most real articles come from Reuters and start with a dateline like "WASHINGTON (Reuters) -", while fake ones don't. Models can partly learn the *source style* rather than truthfulness, so expect lower accuracy on news from other sources. The roadmap item above addresses this.

**Can I use it to fact-check a news site?**
Treat it as a learning project, not a fact-checker. It judges writing patterns, not facts.

## Contact

**Daryappa Mane**: [@daryappa8018](https://github.com/daryappa8018)
**Ishant Nandeshwar**: co-author

Students, Computer Science & Engineering, COEP Technological University, Pune

Project link: [https://github.com/daryappa8018/Fake-News-Detector](https://github.com/daryappa8018/Fake-News-Detector)

## Acknowledgements

- Fake and Real News dataset (ISOT, University of Victoria), via Kaggle
- [scikit-learn](https://scikit-learn.org/)
- [Shields.io](https://shields.io/) for badges

---

<div align="center">

If you found this project helpful, please give it a ⭐!

</div>
