import torch
import torch.nn as nn
import streamlit as st
import numpy as np
import joblib
from sklearn.preprocessing import RobustScaler



class Cl_Model(nn.Module):
    def __init__(self):
        super(Cl_Model, self).__init__()
        self.fc1 = nn.Linear(9, 16)
        self.bn1 = nn.BatchNorm1d(16)
        self.fc2 = nn.Linear(16, 8)
        self.bn2 = nn.BatchNorm1d(8)
        self.fc3 = nn.Linear(8, 3)
        self.activation = nn.LeakyReLU(inplace=True)

    def forward(self, x):
        x=self.fc1(x)
        x=self.activation(x)
        x=self.bn1(x)
        x=self.fc2(x)
        x=self.bn2(x)
        x=self.activation(x)
        x=self.fc3(x)
        return x
    


model = Cl_Model()
model = torch.load('best-model.pt', weights_only=False)
rs = RobustScaler()
rs = joblib.load('robust_scaler.pkl')

st.write("Введите параметры. В скобках указаны референсные значения")
st.number_input("Излучение в ультрафиолетовом диапазоне (10-32)", key = "u")
st.number_input("Излучение в зелёном диапазоне (10-32)", key = "g")
st.number_input("Излучение в красном диапазоне (14-23)", key = "r")
st.number_input("Излучение в околоинфракрасном диапазоне (13-23)", key = "i")
st.number_input("Излучение в инфракрасном диапазоне (10-30)", key = "z")
st.number_input("Красный сдвиг (0-2.5)", key = "redshift")
st.number_input("Модифицированная юлианская дата (51 600-58 500)", key = "MJD")


spec_ID = 5.614883135353543e+18
plate = 4987
u = st.session_state.u
g = st.session_state.g
r = st.session_state.r 
i = st.session_state.i 
z = st.session_state.z 
redshift = st.session_state.redshift 
MJD = st.session_state.MJD

input = [[u, g, r, i, z, spec_ID, redshift, plate, MJD]]
input = rs.transform(input)
output = model(torch.from_numpy(input).float())
codes = {0: "Галактика", 1: "Звезда", 2: "Квазар"}
output = output.detach().numpy()
output_class = np.argmax(output[0])

st.write(output)

st.write(f"Ваш объект - {codes[output_class]}")
