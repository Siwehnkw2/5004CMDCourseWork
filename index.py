
# 1. IMPORT LIBRARIES

import pandas as pd
import matplotlib.pyplot as plt
import time
from multiprocessing import freeze_support

# Machine Learning
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# Parallel Computing
import dask.dataframe as dd
from dask.distributed import Client


if __name__ == '__main__':
    freeze_support()
    
    # 2. LOAD DATASETS
    
    full_data = pd.read_csv("Trips_Full Data.csv")
    distance_data = pd.read_csv("Trips_by_Distance.csv")

    # Clean column names
    full_data.columns = full_data.columns.str.strip()
    distance_data.columns = distance_data.columns.str.strip()


    # 3. DATA PREVIEW

    print("Full Data Preview:")
    print(full_data.head())

    print("\nDistance Data Preview:")
    print(distance_data.head())



    # 4. GRAPH 1: HOME VS TRAVEL

    home = full_data[['Date', 'Population Staying at Home', 'People Not Staying at Home']]

    home.plot(x='Date', kind='bar', figsize=(10,5))
    plt.title("People Staying Home vs Not Staying Home")
    plt.ylabel("Population")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


    # 5. GRAPH 2: TRIPS BY DISTANCE

    trips = distance_data[[
        'Number of Trips <1',
        'Number of Trips 1-3',
        'Number of Trips 3-5',
        'Number of Trips 5-10',
        'Number of Trips 10-25'
    ]].mean()

    trips.plot(kind='bar')
    plt.title("Average Trips by Distance")
    plt.ylabel("Trips")
    plt.tight_layout()
    plt.show()


    # 6. FILTER LARGE TRIPS

    national = distance_data[distance_data['Level'] == "National"]

    trip_10_25 = national[national['Number of Trips 10-25'] > 10000000]
    trip_50_100 = national[national['Number of Trips 50-100'] > 10000000]

    print("\nTrips 10-25 > 10M:")
    print(trip_10_25.head())

    print("\nTrips 50-100 > 10M:")
    print(trip_50_100.head())


    # 7. GRAPH 3: SCATTER (HIGH TRIPS)

    plt.scatter(trip_10_25['Date'], trip_10_25['Number of Trips 10-25'])
    plt.title("Trips 10-25 Above 10 Million")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


    # 8. MACHINE LEARNING (REGRESSION)

    X = distance_data[['Number of Trips 1-3']]
    y = distance_data['Number of Trips 5-10']

    # Remove missing values
    valid_idx = X.notna().values.flatten() & y.notna().values
    X = X[valid_idx]
    y = y[valid_idx]

    # Train model
    model = LinearRegression()
    model.fit(X, y)

    y_pred = model.predict(X)

    # Evaluation
    r2 = r2_score(y, y_pred)
    rmse = mean_squared_error(y, y_pred) ** 0.5

    print("\nModel Performance:")
    print("R2 Score:", r2)
    print("RMSE:", rmse)


    # 9. GRAPH 4: REGRESSION PLOT

    plt.scatter(X, y)
    plt.plot(X, y_pred)
    plt.title("Regression: Trips 1-3 vs Trips 5-10")
    plt.xlabel("Trips 1-3 Miles")
    plt.ylabel("Trips 5-10 Miles")
    plt.tight_layout()
    plt.show()


    # 10. GRAPH 5 (OPTIONAL): DISTRIBUTION

    distance_data[[
        'Number of Trips <1',
        'Number of Trips 1-3',
        'Number of Trips 3-5',
        'Number of Trips 5-10'
    ]].plot()

    plt.title("Trips Distribution Across Distance Ranges")
    plt.tight_layout()
    plt.show()


    # 11. SEQUENTIAL PROCESSING

    start = time.time()

    seq_result = distance_data.groupby('Date').mean(numeric_only=True)

    end = time.time()

    print("\nSequential Processing Time:", end - start)


    # 12. PARALLEL PROCESSING (DASK)

    client = Client()

    dask_data = dd.read_csv("Trips_by_Distance.csv", assume_missing=True)

    start = time.time()

    par_result = dask_data.groupby('Date').mean(numeric_only=True).compute()

    end = time.time()

    print("Parallel Processing Time:", end - start)

    client.close()

    # 13. FINAL OUTPUT CHECK

    print("\nSequential Result Sample:")
    print(seq_result.head())

    print("\nParallel Result Sample:")
    print(par_result.head())
