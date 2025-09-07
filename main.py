import fastf1
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# Finora abbiamo solo importato le librerie necessarie per far funzionare il modello
# Utilizzeremo sklearn per paragonare tre modelli un RandomForest, un GradientBoosting e una LinearRegression
# La libreria Matplotlib ci servirà per plottare i risultati

warnings.filterwarnings('ignore')

# Abilitiamo la cahe di fastf1
fastf1.Cache.enable_cache('cache')

# Definiamo una classe che conterrà i metodi utili per fare predizioni
class F1RacePredictionModel:
    def __init__(self):
        self.models = {} # Contiene i modelli allenati
        self.scalers = {} # contiene gli scaler per normalizzare i dati
        self.encoders = {} # Gli encoder sono utilizzati per convertire le stringhe in numeri
        self.feature_columns = [] # questa lista conterrà le feature utilizzate per predire 

    def collect_race_data(self, years, max_races_per_year = None):
        """
        Raccoglie i dati delle gare per gli anni specificati
        """
        all_race_data = []

        for year in years:
            print(f"Raccogliendo dati per l'anno {year}...")

            schedule = fastf1.get_event_schedule(year)
            race_count = 0

            for idx, event in schedule.iterrows():
                if max_races_per_year and race_count >= max_races_per_year:
                    break

                try:

                    session = fastf1.get_session(year, event['EventName'], 'R')
                    session.load()

                    quali = fastf1.get_session(year, event['EventName'], 'Q')
                    quali.load()

                    race_data = self.extract_race_features(session, quali, event)
                    all_race_data.extend(race_data)
                    race_count += 1

                    print(f"  ✓ {event['EventName']}")

                except Exception as e:
                    print(f"  ✗ Errore con {event['EventName']}: {str(e)}")
                    continue

        return pd.DataFrame(all_race_data)
    
    def extract_race_features(self, race_session, quali_session, event):
        """
        Estrae features rilevanti per ogni pilota da una gara
        """

        race_data = []

        race_results = race_session.results
        quali_results = quali_session.results

        for idx, driver_result in race_results.iterrows():
            try:
                driver_code = driver_result['Abbreviation']

                features = {
                    'year': race_session.date.year,
                    'round': event.get('RoundNumber', 0),
                    'driver': driver_code,
                    'team': driver_result['TeamName'],
                    'grid_position': driver_result['GridPosition'],
                    'finish_position': driver_result['Position'],

                    # Informazioni sul circuito
                    'circuit': event['EventName'],
                    'country': event.get('Country', 'Unknown'),

                    # Performance nelle qualifiche
                    'quali_position': self.get_quali_position(quali_results, driver_code),

                    # Statistiche della gara
                    'points': driver_result.get('Points', 0),
                    'status': driver_result.get('Status', 'Unknown'),
                    'fastest_lap': 1 if driver_result.get('FastestLap') == 1 else 0,
                }
            
                try:

                    driver_data = race_session.laps.pick_driver(driver_code)
                    if not driver_data.empty:
                        features.update({
                            'avg_lap_time': driver_data['LapTime'].dt.total_seconds().mean(),
                            'total_laps': len(driver_data),
                            'pit_stops': len(driver_data[driver_data['PitOutTime'].notna()])
                        })
                
                except:
                    features.update({
                        'avg_lap_time': np.nan,
                        'total_laps': 0,
                        'pit_stops': 0
                    })


                race_data.append(features)
        
            except Exception as e:

                print(f"Errore con pilota {driver_result.get('Abbreviation', 'Unknown')}: {str(e)}")
                continue

        return race_data
    
    def get_quali_position(self, quali_results, driver_code):
        """Ottieni la posizione in qualifica per un pilota"""
        try:
            driver_quali = quali_results[quali_results['Abbreviation'] == driver_code]
            if not driver_quali.empty:
                return driver_quali.iloc[0]['Position']
        except:
            pass
        return np.nan
    
    def engineer_features(self, df):
        """
        Crea features aggiuntive dal dataset base
        """

        df_engineered = df.copy()

        # Features storiche del pilota
        df_engineered = df_engineered.sort_values(['driver', 'year', 'round'])
        #Performance Media del pilota nelle ultime 5 gare
        df_engineered['driver_avg_position_5races'] = df_engineered.groupby('driver')['finish_position'].rolling(5, min_periods = 1).mean().reset_index(drop=True)
        #Performance media del team
        df_engineered['team_avg_position'] = df_engineered.groupby(['team', 'year'])['finish_position'].transform('mean')
        #Posizioni guadagnate/perse
        df_engineered['grid_to_finish_diff'] = df_engineered['grid_position'] - df_engineered['finish_position']
        #features del circuito
        df_engineered['driver_circuit_avg'] = df_engineered.groupby(['driver', 'circuit'])['finish_position'].transform('mean')

                # Encoding delle variabili categoriche
        le_driver = LabelEncoder()
        le_team = LabelEncoder()
        le_circuit = LabelEncoder()
        
        df_engineered['driver_encoded'] = le_driver.fit_transform(df_engineered['driver'].astype(str))
        df_engineered['team_encoded'] = le_team.fit_transform(df_engineered['team'].astype(str))
        df_engineered['circuit_encoded'] = le_circuit.fit_transform(df_engineered['circuit'].astype(str))
        
        # Salva gli encoders per uso futuro
        self.encoders = {
            'driver': le_driver,
            'team': le_team,
            'circuit': le_circuit
        }
        
        return df_engineered

if __name__ == "__main__":
    # Inizializza il modello
    f1_model = F1RacePredictionModel()
    
    # Raccoglie dati (inizia con pochi anni per test)
    print("Raccogliendo dati F1...")
    df = f1_model.collect_race_data(years=[2022, 2023, 2024], max_races_per_year=5)
    
    print(f"\nDati raccolti: {len(df)} record")
    
    
    # Feature engineering
    print("Creando features...")
    df_engineered = f1_model.engineer_features(df)
    print(df)
    
    """
    # Prepara dati per training
    X, y = f1_model.prepare_data(df_engineered)
    
    # Allena modelli
    print("\nAllenando modelli...")
    results = f1_model.train_models(X, y)
    
    print("\n=== RISULTATI FINALI ===")
    for model_name, result in results.items():
        print(f"{model_name}: RMSE = {result['rmse']:.3f}, R² = {result['r2']:.3f}")

    """

    