#Testing my eda_toolkit by running it on real data: 
from sklearn.datasets import fetch_california_housing 
from eda_toolkit import quick_look, outlier_report, correlation_report

housing = fetch_california_housing(as_frame=True)
df = housing.frame 

quick_look(df) 
outlier_report(df,"AveRooms")
correlation_report(df, "MedHouseVal")