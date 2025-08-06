import streamlit as st 
# 'batting_team', 'bowling_team', 'city', 'runs_left', 'balls_left',
# 'wickets', 'total_runs_x', 'crr', 'rrr', 'result']
import pickle
from sklearn.metrics import accuracy_score
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

with open("pipe.pkl", 'rb') as file:
    pipe = pickle.load(file)


st.title("IPL Win Prediction")
teams = ['Sunrisers Hyderabad', 'Mumbai Indians','Royal Challengers Bangalore',
       'Kolkata Knight Riders', 'Kings XI Punjab',
       'Chennai Super Kings', 'Rajasthan Royals',
       'Delhi Capitals']
batting_team = st.selectbox("Select Batting Team",sorted(teams))
bowling_team = st.selectbox("Select Bowling Team",sorted(teams))
cities = ['Hyderabad', 'Bangalore', 'Mumbai', 'Indore', 'Kolkata', 'Delhi',
       'Chandigarh', 'Jaipur', 'Chennai', 'Cape Town', 'Port Elizabeth',
       'Durban', 'Centurion', 'East London', 'Johannesburg', 'Kimberley',
       'Bloemfontein', 'Ahmedabad', 'Cuttack', 'Nagpur', 'Dharamsala',
       'Visakhapatnam', 'Pune', 'Raipur', 'Ranchi', 'Abu Dhabi',
       'Sharjah', 'Mohali', 'Bengaluru'] 
city = st.selectbox("Select City",sorted(cities))
target = st.number_input("Enter Target", min_value=1)
runs_scored = st.number_input("Enter Runs Scored", min_value=1)
runs_left = target - runs_scored

overs = []
balls_map = {}

for over in range(0, 20):      # 0 to 19 overs
    for ball in range(0, 6):   # ball 0 to 5 (i.e., .0 to .5)
        val = round(over + ball / 10, 1)
        overs.append(val)
        ball_number = over * 6 + ball
        balls_map[val] = ball_number

overs = np.array(overs)
# print("Overs array:\n", overs)

# print("Balls at 1.1 =", balls_map[1.1])  # Should print 7
# print("Balls at 5.1 =", balls_map[5.1])

num = np.arange(1,21)
o = st.selectbox("Select The Number Of Overs Finished",overs)
balls_left = 120 - balls_map[o]

wickets_input = st.number_input("Enter The Number Of Wickets", min_value=0, max_value=10, step=1)
wickets = 10 - wickets_input

if o == 0:
    crr = 0
else:
    crr = runs_scored / o

if (19.5 - o) == 0:
    rrr = 0
else:
    rrr = runs_left / (19.5 - o)

total_runs_x = target

df = pd.DataFrame({
    'batting_team': [batting_team],
    'bowling_team': [bowling_team],
    'city': [city],
    'runs_left': [runs_left],
    'balls_left': [balls_left],
    'wickets': [wickets],
    'total_runs_x': [total_runs_x],
    'crr': [crr],
    'rrr': [rrr]
})
if st.button("Get Prediction "):
    x = pipe.predict_proba(df)
    loss_prob = x[0][0] * 100.1
    win_prob = x[0][1] * 100.1

    st.markdown(f"### 🏏 {batting_team} Win Probability: **{win_prob:.2f}%**")
    st.markdown(f"### 🎯 {bowling_team} Win Probability: **{loss_prob:.2f}%**")