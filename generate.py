import numpy as np
import pandas as pd 

TRANING_VECKOR = 140
TEST_VECKOR = 16

with pd.ExcelFile('larm_main_clean.xlsx') as xls:
    train_data = pd.read_excel(xls, sheet_name='träning').drop(0)
    test_data = pd.read_excel(xls, sheet_name='test')

timmar_träning = (train_data['TID'].astype(float) // 3600).astype(int) % 168
tot_larm_träning = np.bincount(timmar_träning, minlength=168)
lambda_hat = tot_larm_träning / TRANING_VECKOR

timmar_test = (test_data['TID'].astype(float) // 3600).astype(int) % 168
tot_larm_test = np.bincount(timmar_test, minlength=168)

sim_veckor = np.random.poisson(lambda_hat, size=(TEST_VECKOR, 168))

sim_tidslinje = sim_veckor.ravel()

tot_larm_sim = sim_veckor.sum(axis=0)

förväntat_larm = lambda_hat * TEST_VECKOR
simulerade_larm = np.random.poisson(förväntat_larm, size=(2000, 168))
lower_bound = np.percentile(simulerade_larm, 2.5, axis=0)
upper_bound = np.percentile(simulerade_larm, 97.5, axis=0)

inom_intervallet = np.mean((tot_larm_test >= lower_bound) & (tot_larm_test <= upper_bound)) * 100
mae = np.mean(np.abs(tot_larm_test - förväntat_larm))

print(f"Verkligt totalt antal larm (16 v):   {tot_larm_test.sum()}")
print(f"Simulerat totalt antal larm (16 v):  {tot_larm_sim.sum()}")
print(f"Förväntat totalt antal larm (16 v):  {förväntat_larm.sum():.1f}")
print(f"Genomsnittligt fel per timme (MAE):  {mae:.2f} larm")
print(f"Andel timmar inom 95 %-intervallet:  {inom_intervallet:.1f} %")


