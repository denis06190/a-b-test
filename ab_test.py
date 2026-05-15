import pandas as pd
import numpy as np
import scipy.stats as stats
import statsmodels.stats.api as sms
from statsmodels.stats.power import TTestIndPower
from statsmodels.stats.proportion import proportions_ztest
from scipy.stats import mannwhitneyu
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use('ggplot')


print("--- Завантаження даних ---")
df_hist = pd.read_csv('ab_test_task_historical_data.csv')
for col in ['date_reg', 'date_first_payment', 'date_spent_15_credits']:
    df_hist[col] = pd.to_datetime(df_hist[col])

df_test = pd.read_csv('ab_test_task_data.csv')
for col in ['date_reg', 'date_first_payment', 'date_spent_15_credits', 'date_reminder']:
    df_test[col] = pd.to_datetime(df_test[col])

# ==========================================
# 2. АНАЛІЗ ІСТОРИЧНИХ ДАНИХ (SAMPLE SIZE)
# ==========================================
hist_total = len(df_hist)
hist_paid = df_hist['date_first_payment'].notna().sum()
hist_cr = hist_paid / hist_total

print(f"\n--- Розрахунок вибірки (на основі історії) ---")
print(f"Історичний Overall CR: {hist_cr:.4f}")

# Очікуваний ефект (MDE = 10%)
mde_rel = 0.10
expected_cr = hist_cr * (1 + mde_rel)

effect_size = sms.proportion_effectsize(hist_cr, expected_cr)
power_analysis = TTestIndPower()
sample_size_per_group = power_analysis.solve_power(effect_size=effect_size, power=0.8, alpha=0.05, ratio=1)

print(f"Необхідно користувачів на 1 групу (MDE 10%): {int(sample_size_per_group)}")
print(f"Всього потрібно: {int(sample_size_per_group * 2)}")

# ==========================================
# 3. АНАЛІЗ РЕЗУЛЬТАТІВ ТЕСТУ
# ==========================================
print("\n--- Результати A/B тесту ---")
# Загальна агрегація
res = df_test.groupby('match').agg(
    total_users=('id_user', 'count'),
    reached_15=('date_spent_15_credits', lambda x: x.notna().sum()),
    paid=('date_first_payment', lambda x: x.notna().sum()),
).reset_index()

res['reached_15_rate'] = res['reached_15'] / res['total_users']
res['overall_cr'] = res['paid'] / res['total_users']

# Агрегація для цільової аудиторії (ті, хто дійшов до 15 кредитів)
df_test_15 = df_test[df_test['date_spent_15_credits'].notna()]
res_15 = df_test_15.groupby('match').agg(
    users_15=('id_user', 'count'),
    paid_15=('date_first_payment', lambda x: x.notna().sum())
).reset_index()
res_15['cr_15'] = res_15['paid_15'] / res_15['users_15']

final_res = pd.merge(res, res_15, on='match')
print(final_res[['match', 'total_users', 'reached_15_rate', 'overall_cr', 'cr_15']])

# ==========================================
# 4. СТАТИСТИЧНІ ТЕСТИ (Z-test)
# ==========================================
print("\n--- Статистична значущість ---")

# 4.1. Health check (A/A test) - чи не вплинув тест на проходження воронки до 15 кредитів
z_stat_r15, p_val_r15 = proportions_ztest(final_res['reached_15'], final_res['total_users'])
print(f"Дійшли до 15 кредитів (A/A check): p-value = {p_val_r15:.4f}")

# 4.2. Overall CR
z_stat_cr, p_val_cr = proportions_ztest(final_res['paid'], final_res['total_users'])
print(f"Overall CR Z-test: p-value = {p_val_cr:.4f}")

# 4.3. CR цільової аудиторії
z_stat_15, p_val_15 = proportions_ztest(final_res['paid_15'], final_res['users_15'])
print(f"CR (ті, що витратили 15) Z-test: p-value = {p_val_15:.4f}")

# ==========================================
# 5. АНАЛІЗ ЧАСУ ДО ОПЛАТИ (Time to Payment)
# ==========================================
print("\n--- Аналіз часу до оплати ---")
df_test['time_to_pay_from_15'] = (df_test['date_first_payment'] - df_test['date_spent_15_credits']).dt.total_seconds() / 3600

paid_after = df_test[(df_test['date_first_payment'].notna()) & 
                     (df_test['date_spent_15_credits'].notna()) & 
                     (df_test['date_first_payment'] >= df_test['date_spent_15_credits'])]

print("Середній час до оплати (в годинах):")
print(paid_after.groupby('match')['time_to_pay_from_15'].mean())

# Тест Манна-Вітні для порівняння розподілів часу
u_stat, p_val_mw = mannwhitneyu(
    paid_after[paid_after['match']==0]['time_to_pay_from_15'], 
    paid_after[paid_after['match']==1]['time_to_pay_from_15']
)
print(f"Mann-Whitney U test p-value: {p_val_mw:.4f}")

# ==========================================
# 6. ВІЗУАЛІЗАЦІЯ
# ==========================================
# 1. Графік Overall CR
fig, ax = plt.subplots(figsize=(8, 6))
sns.barplot(x='match', y='overall_cr', data=final_res, palette='Blues', ax=ax)
ax.set_title('Загальна конверсія в першу оплату (Overall CR)')
ax.set_xticklabels(['Контроль (0)', 'Тест (1)'])
ax.set_ylabel('Conversion Rate')
for i, val in enumerate(final_res['overall_cr']):
    ax.text(i, val + 0.001, f"{val*100:.2f}%", ha='center', fontweight='bold', fontsize=12)
plt.show()

# 2. Графік Time to Payment (CDF)
fig, ax = plt.subplots(figsize=(10, 6))
sns.ecdfplot(data=paid_after, x='time_to_pay_from_15', hue='match', palette=['blue', 'red'])
ax.set_xlim(0, 100) # Дивимось на перші 100 годин
ax.set_title('Кумулятивна функція розподілу: Час до оплати (год. після витрати 15 кр.)')
ax.set_xlabel('Години')
ax.set_ylabel('Кумулятивна частка користувачів')
plt.legend(title='Група', labels=['Тест (1)', 'Контроль (0)'])
plt.show()