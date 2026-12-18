from pathlib import Path
import json, joblib
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

ROOT=Path(__file__).resolve().parent
df=pd.read_csv(ROOT/"house_price_data.csv")
X=df.drop(columns=["Price_INR"]); y=df["Price_INR"]
num=["Area_sqft","Bedrooms","Bathrooms","Property_Age_Years","Distance_to_City_km","Parking_Spaces"]
cat=["Location_Category"]
prep=ColumnTransformer([
 ("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num),
 ("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),cat)
])
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
models={
 "Simple Linear Regression (Area only)":Pipeline([("prep",ColumnTransformer([("area",StandardScaler(),["Area_sqft"])])),("model",LinearRegression())]),
 "Multiple Linear Regression":Pipeline([("prep",prep),("model",LinearRegression())]),
 "Decision Tree Regression":Pipeline([("prep",prep),("model",DecisionTreeRegressor(max_depth=8,min_samples_leaf=5,random_state=42))]),
 "Random Forest Regression":Pipeline([("prep",prep),("model",RandomForestRegressor(n_estimators=200,min_samples_leaf=3,random_state=42,n_jobs=-1))])
}
rows=[]; preds=Xte.copy(); preds.insert(0,"Original_Row_Index",Xte.index); preds["Actual_Price_INR"]=yte
for name,m in models.items():
 m.fit(Xtr,ytr); p=m.predict(Xte); mse=mean_squared_error(yte,p)
 rows.append({"Model":name,"MAE_INR":mean_absolute_error(yte,p),"MSE_INR2":mse,"RMSE_INR":np.sqrt(mse),"R2_Score":r2_score(yte,p)})
 preds[name+"_Prediction_INR"]=np.round(p).astype(int)
 joblib.dump(m,ROOT/(name.lower().replace(" ","_").replace("(","").replace(")","").replace("-","_")+".joblib"))
comparison=pd.DataFrame(rows).sort_values("RMSE_INR")
comparison.to_csv(ROOT/"model_comparison.csv",index=False)
preds.to_csv(ROOT/"prediction_results.csv",index=False)
best_name=comparison.iloc[0]["Model"]; best=models[best_name]; joblib.dump(best,ROOT/"best_house_price_model.joblib")
(ROOT/"evaluation_results.json").write_text(json.dumps({"train_rows":len(Xtr),"test_rows":len(Xte),"best_model_by_lowest_RMSE":best_name,"metrics":rows},indent=2))
ax=comparison.set_index("Model")[["MAE_INR","RMSE_INR"]].plot(kind="bar",figsize=(12,6))
ax.set_title("Regression Model Error Comparison (INR)"); ax.set_ylabel("Error in INR (lower is better)"); ax.tick_params(axis="x",rotation=18); ax.grid(axis="y",alpha=.25)
plt.tight_layout(); plt.savefig(ROOT/"regression_error_comparison.png",dpi=160); plt.close()
bp=best.predict(Xte)
fig,ax=plt.subplots(figsize=(7,6)); ax.scatter(yte,bp,alpha=.65)
lo=min(yte.min(),bp.min()); hi=max(yte.max(),bp.max()); ax.plot([lo,hi],[lo,hi],"--")
ax.set_xlabel("Actual price (INR)"); ax.set_ylabel("Predicted price (INR)"); ax.set_title("Actual vs Predicted — "+best_name)
plt.tight_layout(); plt.savefig(ROOT/"actual_vs_predicted.png",dpi=160); plt.close()
sample=pd.DataFrame([{"Area_sqft":1500,"Bedrooms":3,"Bathrooms":2,"Property_Age_Years":8,"Distance_to_City_km":7.5,"Parking_Spaces":1,"Location_Category":"Standard"}])
(ROOT/"sample_prediction.txt").write_text(f"Best model: {best_name}\nPredicted price: INR {best.predict(sample)[0]:,.0f}\n")
print(comparison.to_string(index=False)); print((ROOT/"sample_prediction.txt").read_text())
