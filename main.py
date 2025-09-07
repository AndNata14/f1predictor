import fastf1
import matplotlib.pyplot as plt
import fastf1.plotting

fastf1.plotting.setup_mpl(color_scheme='fastf1')

session = fastf1.get_session(2024, 'Monza', 'R')

session.load()
fast_lec = session.laps.pick_drivers("16").pick_fastest()
lec_car_data = fast_lec.get_car_data()
t = lec_car_data['Time']
s = lec_car_data['Speed']

fig, ax = plt.subplots()
ax.plot(t, s, label='Fast')
ax.set_xlabel('Time')
ax.set_ylabel('Speed [Km/h]')
ax.set_title('Leclerc is')
ax.legend()
plt.show()
