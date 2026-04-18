import pandas as pd
import os
import numpy as np
from datetime import datetime

import sklearn
from sklearn import model_selection

class Main:
    __a: int = 1
    __filename: str = ""

    @classmethod
    def pr(cls, a: str, b: object = None) -> None:
        print(f"{Main.__a} -) {datetime.now()}")
        print(f"------- {a} --------\n")
        if b is not None:
            print(f">>>>>>>>>>\n {b} \n<<<<<<<<<<")
        print("\n\n")
        Main.__a += 1

    def __init__(self) -> None:
        Main.__filename = "/Users/prsaketh/Desktop/PRSaketh/personal/2026MLWithDad/student-mat.csv"

    def getDF(self) -> pd.DataFrame:
        return pd.read_csv(Main.__filename)

    def generateStatsDF(self, pdf: pd.DataFrame) -> pd.DataFrame:
        myDF: pd.DataFrame = pd.DataFrame(data=pdf.describe().T, index=pdf.columns.values)
        myDF["nulls"] = pdf.isna().sum()
        myDF["notNulls"] = pdf.notna().sum()
        myDF["dataType"] = pdf.dtypes.values
        myDF["uniqueCount"] = [pdf[vcol].nunique() for vcol in pdf.columns.values]
        myDF["uniques"] = [">5" if pdf[vcol].nunique() > 5 else pdf[vcol].unique() for vcol in pdf.columns.values]
        Main.pr("stats are mentioned here:", myDF.sort_values(by="dataType", ascending=False))
        return myDF

    def cleanMetaData(self, pdf: pd.DataFrame, sdf: pd.DataFrame) -> pd.DataFrame:
        myDF: pd.DataFrame = pdf.astype({c: "str" for c in ["goout", "health", "Walc", "Dalc", "freetime", "famrel", "traveltime", "Medu", "Fedu", "studytime"]})
        return self.cleanupAbsences(myDF, sdf)

    def cleanupAbsences(self, pdf: pd.DataFrame, sdf: pd.DataFrame) -> pd.DataFrame:
        validLength: float = 1.5 * (sdf.loc["absences", "75%"] - sdf.loc["absences", "25%"])
        lowerBound: float = sdf.loc["absences", "25%"] - validLength
        upperBound: float = sdf.loc["absences", "75%"] + validLength
        
        outliers: pd.DataFrame = pdf.query("absences > @upperBound | absences < @lowerBound")
        self.pr("The outliers are ", outliers)
        outliersIndex = outliers.index
        cleanedpdf = pdf.drop(outliersIndex)
        return cleanedpdf
    
    def splitInputOutputData(self, pdf: pd.DataFrame) -> (pd.DataFrame, pd.DataFrame):
        return pdf.drop("G3", axis=1), pdf["G3"]
    
    def splitCategoricalContinuousData(self, pdf: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        categorical: pd.DataFrame = pdf.select_dtypes(include=["object"])
        continuous: pd.DataFrame = pdf.select_dtypes(exclude=["object"])
        Main.pr("categorical columns are ", categorical)
        Main.pr("continuous columns are ", continuous)
        return categorical, continuous
    
    def splitTestTrainData(self, X: pd.DataFrame, y: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        XTrain, XTest, yTrain, yTest = model_selection.train_test_split(X, y, test_size=0.2)
        Main.pr("XTrain is ", XTrain)
        Main.pr("yTrain is ", yTrain)
        Main.pr("XTest is ", XTest)
        Main.pr("yTest is ", yTest)
        return XTrain, XTest, yTrain, yTest
    
    def cleanCategoricalData(self, trainDF: pd.DataFrame, testDF: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        dropCols = ["schoolsup", "Dalc", "goout", "freetime", "romantic", "higher", "nursery", "paid", "sex", "famsup", "guardian", "reason", "Fjob", "Mjob", "traveltime", "Pstatus", "famsize", "address"]
        cleanedTrain: pd.DataFrame = trainDF.drop(dropCols, axis=1, inplace=False)
        cleanedTest: pd.DataFrame = testDF.drop(dropCols, axis=1, inplace=False)
        Main.pr("cleaned categorical train data is ", cleanedTrain)
        Main.pr("cleaned categorical test data is ", cleanedTest)
        return cleanedTrain, cleanedTest
    
    def cleanContinuousData(self, trainDF: pd.DataFrame, testDF: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        #scaler:sklearn.preprocessing.StandardScaler = sklearn.preprocessing.StandardScaler()
        #scaler.fit(trainDF)
        scaler:sklearn.preprocessing.MinMaxScaler = sklearn.preprocessing.MinMaxScaler()
        scaler.fit(trainDF)
        trainScaled = scaler.transform(trainDF)
        testScaled = scaler.transform(testDF)
        cleanedTrain:pd.DataFrame = pd.DataFrame(data=trainScaled, columns=trainDF.columns.values, index=trainDF.index)
        cleanedTest:pd.DataFrame = pd.DataFrame(data=testScaled, columns=testDF.columns.values, index=testDF.index)
        Main.pr("cleaned continuous train data is ", cleanedTrain)
        Main.pr("cleaned continuous test data is ", cleanedTest)
        return cleanedTrain, cleanedTest
    

    def encodeCategoricalData(self, trainDF: pd.DataFrame, testDF: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        onehotencoder: sklearn.preprocessing.OneHotEncoder = sklearn.preprocessing.OneHotEncoder(sparse_output=False, drop="first")
        onehotencoder.fit(trainDF)
        trainResult = onehotencoder.transform(trainDF)
        testResult = onehotencoder.transform(testDF)
        featureNames = onehotencoder.get_feature_names_out(trainDF.columns.values)
        cleanedTrain: pd.DataFrame = pd.DataFrame(data=trainResult, columns=featureNames, index=trainDF.index)
        cleanedTest: pd.DataFrame = pd.DataFrame(data=testResult, columns=featureNames, index=testDF.index)
        Main.pr("encoded categorical train data is ", cleanedTrain)
        Main.pr("encoded categorical test data is ", cleanedTest)
        return cleanedTrain, cleanedTest
    
    def prepareModel(self, xt: pd.DataFrame, yt: pd.DataFrame) -> sklearn.linear_model.LinearRegression:
        model: sklearn.linear_model.LinearRegression = sklearn.linear_model.LinearRegression(positive=True)
        model.fit(xt, yt)
        coef = model.coef_
        intercept = model.intercept_
        Main.pr("coefs are ", coef)
        Main.pr("intercept is ", intercept)
        
        equation: str = "G3 = " + " + ".join([f"{coef[i]} * {xt.columns.values[i]}\n" for i in range(len(coef))]) + f" + {intercept}"
        Main.pr("equation is ", equation)
        return model

    def predict(self, model: sklearn.linear_model.LinearRegression, xt: pd.DataFrame, yt: pd.DataFrame) -> None:
        predictions = model.predict(xt)
        predictResults: pd.DataFrame = pd.DataFrame()
        predictResults["predicted"] = predictions
        predictResults["actual"] = yt.values #indexes all scrambled up because they were randomly chosen, unlike the predictions which go from 0 to the length
        Main.pr("predicted vs actual is ", predictResults)
        predictResults["diff"] = (predictResults["predicted"] - predictResults["actual"]).abs()
        Main.pr("predicted vs actual with diff is ", predictResults)
        Main.pr("average diff is ", predictResults["diff"].mean())
        

    def main(self) -> None:
        df: pd.DataFrame = self.getDF()
        statsDF = self.generateStatsDF(df)
        df = self.cleanMetaData(df, statsDF)
        statsDF = self.generateStatsDF(df)
        self.pr("cleaned up stats:", statsDF.sort_values(by="dataType", ascending=False))
        X, y = self.splitInputOutputData(df) 
        XTrain, XTest, yTrain, yTest = self.splitTestTrainData(X, y)
        XTrainCategorical, XTrainContinuous = self.splitCategoricalContinuousData(XTrain)
        XTestCategorical, XTestContinuous = self.splitCategoricalContinuousData(XTest)
        

        XTrainCategorical, XTestCategorical = self.cleanCategoricalData(XTrainCategorical, XTestCategorical)
        XTrainCategorical, XTestCategorical = self.encodeCategoricalData(XTrainCategorical, XTestCategorical)

        XTrainContinuous, XTestContinuous = self.cleanContinuousData(XTrainContinuous, XTestContinuous)
        XTrainComb = pd.concat([XTrainCategorical, XTrainContinuous], axis=1)
        XTestComb = pd.concat([XTestCategorical, XTestContinuous], axis=1)
        Main.pr("XTrainComb is ", XTrainComb)
        Main.pr("XTestComb is ", XTestComb)
        
        model: sklearn.linear_model.LinearRegression = self.prepareModel(XTrainComb, yTrain)
        self.predict(model, XTestComb, yTest)
        # print("\n\n\n\n")
        # self.predict(model, XTrainComb, yTrain)


if __name__ == "__main__":
    m = Main()
    m.pr("hi")
    m.pr("hi", "bye")
    m.main()

