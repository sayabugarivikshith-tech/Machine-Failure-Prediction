So first import all the libraries from python which are mentioned in the requirements
Then the first step of machine learning pipeline data collection
Collect the data from the given CSV file using pandas.
Then data preprocessing.The given data might not be able to understand by the machine so the data preprocessing is the method where the conversion of data to machine understandable
language is called data preprocessing.It convert raw data into clean,organized and suitable from for the machine.In our project we use OneHotCoder and StandardScalar.
OneHotEncoder is used to convert the variables into numerical values.Whereas StandardScalar is used to standardise numerical values.
DataSplitting-Means dividing the data into train and testing types.Training type data means the data which is used by the machine will train.Testing type data means the data which 
is tested by the machine once it is done with the training.Then in training data we have another type of data called validation data,which is used to compare models and select the 
thresholds.In our project we have divided testing and training data into 20% and 80% respectively which means the machine uses 80% of the available data to train and 20% of the 
remaining data to test.
We used feature engineering also which is using the available data to create new data which helps ,machine learn and perform better based on its learning.In our project we have created
new columns like temperature difference, torque-Rotationalspeed product which will give result to the mechanical power and also temperature ratio.
Then the next step in the machine learning pipeline is model building.Model building is the process of selecting a machine learning algorithm and training it based on that algorithm
so that it can learn patterns and make predictions on new data.Algorithms used in our project are LogisticRegression,DecisionTree,RandomForestClassifer.Then using fit to make the machine
train from the given algorithms and set of data passed through that algorithm.
Next Is Hyperparameter tuning-Which means the process of finding the best combination of settings for a machine learning algorithm to improve its performance.
In our project we have used grid searchcv to find the best hyper meters.It Cretes the list of hyperparameter values, creates different combinations and train and evaluate models based on that.Then we tuned all the methods.Found all the parameters then we selected F1 score for knowing which method is best for training the model.
Next phase is Model Evaluation in this stage the measuring of how well a trained machine learning model performs on unseen data.It helps to know weather the model makes correct descions or wrong decsions.In our model we have predicted accuracy,f1 score,prescion,recall,confusion matrix to understand how well the model is working.
Then we have done decision threshold optimisation which means the process of selecting a suitable probability cutoff for classifying the output into different classes.
By default, the classification threshold is 0.5.
In our project:
If the predicted probability is greater than or equal to the selected threshold, the machine is classified as a failure.
If the predicted probability is below the threshold, the machine is classified as a non-failure.We used the Precision-Recall Curve and F1-score to find a suitable threshold using validation data.After selecting the threshold, we used it to make predictions on the test data and performed the final evaluation.
So using machine learning algorithm and libraries of python we have found out how to train a machine based on the very large amount of data.The machine understand the data and predict the outputs based on it.Machine learning doesn't simply memorise the available data; it learns patterns from training data and uses those patterns to predict outcomes for unseen data.
