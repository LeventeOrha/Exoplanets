# Exoplanet classification
This repository contains the codes and the plots for paper *Classification of exoplanets with machine learning*. Main goal is to have a model that can classificate exoplanets quickly and precisly, if they are habitable or not.

The source datafile contains some basic information about the planets, about the host star, and a bunch of derived data, which are based on some assumptions. Two models were created, one for the basic data (*_basic* in the filenames) and one for all the data (*_all* in the filenames). All plots with decriptive filenames are in the directory `Plots`.



## Codes
Contains a few *Python* codes. The two files `LogisticRegression.py` and `FFNN.py` are just header files, contain the important functions for Logistic Regression and a Feed Forward Neural Network, respectively. These are hard-coded methods.

The code `Classification.py` is the main code, runs both Logistic Regression and the Neural Network after each other, creating files: 
- Accuracy of the models against the values of three different parameters ($\lambda$, $\eta$, epoch) (plot),
- Confusion matrix for both model (plot),
- Importance of the different features based on the Logistic Regression (plot),
- A simple table, containing the best-fitting hyperparameters for both models (text).

Other code `Decision_Tree.py` is a simple Decision tree with the help of scikit-learn. At the end, it plots the tree itself. Note, when using `StandardScaler()`, the threshold values on the tree are not actual values in the database.

The file `Histogram.py` creates two histograms about the features, divided for the habitable and non-habitable planets. The first one shows all features in the datafile, the second one only the four most important ones based on the importance of features plot from Logistic Regression.

All data are contained in `Selected_data.csv`, and the same in `Selected_data.xlsx`, just formatted properly.

The simple text file `Names_n_dims.txt` contains the names of all features and the dimensions of them, for creating and labeling the plots properly.