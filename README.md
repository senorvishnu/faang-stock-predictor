# FAANG Stock Price Predictor 📈

A machine learning application to predict FAANG (Facebook, Apple, Amazon, Netflix, Google) stock closing prices using advanced regression models, Streamlit web interface, and MLflow experiment tracking.
PFA the document for Detailed Explanation - https://docs.google.com/document/d/1HX6mBMNyk5YQXaoZ58_-9JWMaR_b2q4r3ZC4yn_5J5U/edit?usp=sharing

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![MLflow](https://img.shields.io/badge/MLflow-2.8+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 🚀 Features

- **Multiple ML Models**: Linear Regression, Random Forest, XGBoost
- **Time-Series Aware**: Proper chronological train/test split
- **Interactive Web App**: Streamlit interface for easy predictions
- **Experiment Tracking**: MLflow integration for model comparison
- **Data Preprocessing**: Automatic handling of missing values and outliers
- **Feature Engineering**: OHLCV + fundamental analysis features

## 📋 Prerequisites

- Python 3.8 or higher
- FAANG.csv dataset (included in repository)

## 🛠️ Installation

### Option 1: Quick Install (Recommended)

```bash
# Clone the repository
git clone https://github.com/yourusername/faang-stock-predictor.git
cd faang-stock-predictor

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows:
.\.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Option 2: Development Install

```bash
# Clone and install in development mode
git clone https://github.com/yourusername/faang-stock-predictor.git
cd faang-stock-predictor
pip install -e .
```

## 🎯 Quick Start

1. **Test Setup** (Optional but recommended)
```bash
python test_setup.py
```

2. **Explore Data** (Optional)
```bash
jupyter notebook EDA.ipynb
```

3. **Train Models**
```bash
python train.py --csv Faang.csv --experiment faang-regression --model_dir models/best_model
```

4. **Launch Web App**
```bash
streamlit run app.py
```

5. **View Results**
- Open your browser to `http://localhost:8501`
- Enter stock features and get predictions!

## 📊 Project Structure

```
faang-stock-predictor/
├── src/
│   └── utils/
│       └── data_utils.py      # Data preprocessing utilities
├── app.py                     # Streamlit web application
├── train.py                   # Model training script
├── test_setup.py              # Setup verification script
├── EDA.ipynb                  # Exploratory data analysis
├── requirements.txt           # Python dependencies
├── setup.py                   # Package setup
├── README.md                  # This file
├── LICENSE                    # MIT License
└── Faang.csv                  # Dataset (not included in repo)
```

## 🔧 Usage

### Training Models

```bash
python train.py --csv Faang.csv --experiment faang-regression --model_dir models/best_model
```

**Parameters:**
- `--csv`: Path to your FAANG dataset
- `--experiment`: MLflow experiment name
- `--model_dir`: Directory to save the best model

### Web Application

```bash
streamlit run app.py
```

The app provides:
- Data preview
- Interactive feature input
- Real-time predictions
- Model performance metrics

## 📈 Model Performance

The application trains and compares three models:
- **Linear Regression**: Baseline model
- **Random Forest**: Ensemble method with 300 trees
- **XGBoost**: Gradient boosting with optimized parameters

Metrics tracked:
- **MAE**: Mean Absolute Error
- **RMSE**: Root Mean Square Error  
- **R²**: Coefficient of determination

## 🐛 Troubleshooting

### Installation Issues
```bash
# If pandas installation fails
pip install --only-binary=all pandas

# For Visual Studio build errors (Windows)
pip install --only-binary=all numpy scikit-learn pandas
```

### MLflow Issues
- The training script uses local SQLite tracking
- No need to run `mlflow ui` separately
- Check logs in `mlruns/` directory

### Common Errors
- **"Date column missing"**: Ensure your CSV has a "Date" column
- **"Close column missing"**: Ensure your CSV has a "Close" column
- **Import errors**: Verify all dependencies are installed

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- FAANG dataset providers
- Streamlit team for the amazing web framework
- MLflow team for experiment tracking
- Scikit-learn and XGBoost communities

## 📞 Support

If you encounter any issues or have questions:
1. Check the [troubleshooting section](#-troubleshooting)
2. Open an issue on GitHub
3. Review the [EDA notebook](EDA.ipynb) for data insights

---

**Note**: This is a demonstration project for educational purposes. Stock predictions should not be used as the sole basis for investment decisions.

