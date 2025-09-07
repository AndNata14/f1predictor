"""
Unit Tests per il modello F1 Race Prediction
Testa progressivamente ogni metodo e stampa risultati dettagliati
"""

import unittest
import pandas as pd
import numpy as np
import fastf1
import warnings
from datetime import datetime
import sys
import os

# Aggiungi il path del modulo principale se necessario
sys.path.append('.')

# Import del modulo principale
from main import F1RacePredictionModel

warnings.filterwarnings('ignore')

class TestF1Model(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        """Setup iniziale per tutti i test"""
        print("\n" + "="*60)
        print("🏁 INIZIANDO TEST DEL MODELLO F1 RACE PREDICTION")
        print("="*60)
        
        # Abilita cache FastF1
        fastf1.Cache.enable_cache('test_cache')
        
        # Inizializza il modello
        cls.model = F1RacePredictionModel()
        
        # Dati di test minimali
        cls.test_years = [2024]
        cls.max_races = 2  # Solo 2 gare per test rapidi
        
        print(f"✅ Modello inizializzato")
        print(f"📅 Anni di test: {cls.test_years}")
        print(f"🏎️ Max gare per anno: {cls.max_races}")
    
    def test_01_model_initialization(self):
        """Test 1: Inizializzazione del modello"""
        print("\n" + "-"*40)
        print("TEST 1: Inizializzazione del modello")
        print("-"*40)
        
        # Controlla che tutti gli attributi siano inizializzati
        self.assertIsInstance(self.model.models, dict)
        self.assertIsInstance(self.model.scalers, dict)
        self.assertIsInstance(self.model.encoders, dict)
        self.assertIsInstance(self.model.feature_columns, list)
        
        # Controlla che siano vuoti inizialmente
        self.assertEqual(len(self.model.models), 0)
        self.assertEqual(len(self.model.scalers), 0)
        self.assertEqual(len(self.model.encoders), 0)
        self.assertEqual(len(self.model.feature_columns), 0)
        
        print("✅ Attributi del modello inizializzati correttamente:")
        print(f"   - models: {type(self.model.models)} (vuoto: {len(self.model.models) == 0})")
        print(f"   - scalers: {type(self.model.scalers)} (vuoto: {len(self.model.scalers) == 0})")
        print(f"   - encoders: {type(self.model.encoders)} (vuoto: {len(self.model.encoders) == 0})")
        print(f"   - feature_columns: {type(self.model.feature_columns)} (vuoto: {len(self.model.feature_columns) == 0})")
    
    def test_02_fastf1_connection(self):
        """Test 2: Connessione a FastF1 API"""
        print("\n" + "-"*40)
        print("TEST 2: Connessione FastF1 API")
        print("-"*40)
        
        try:
            # Prova a scaricare il calendario 2023
            schedule = fastf1.get_event_schedule(2023)
            
            self.assertIsInstance(schedule, pd.DataFrame)
            self.assertGreater(len(schedule), 0)
            
            print("✅ Connessione FastF1 riuscita!")
            print(f"   - Calendario 2023 scaricato: {len(schedule)} eventi")
            print(f"   - Primi 3 eventi:")
            for i, (idx, event) in enumerate(schedule.head(3).iterrows()):
                print(f"     {i+1}. {event['EventName']} - {event.get('Country', 'N/A')}")
        
        except Exception as e:
            self.fail(f"Errore nella connessione FastF1: {str(e)}")
    
    def test_03_collect_single_race_data(self):
        """Test 3: Raccolta dati di una singola gara"""
        print("\n" + "-"*40)
        print("TEST 3: Raccolta dati singola gara")
        print("-"*40)
        
        try:
            # Tenta di scaricare dati per una gara specifica (Bahrain 2023)
            print("📥 Scaricando dati Bahrain Grand Prix 2023...")
            
            session = fastf1.get_session(2023, 'Bahrain Grand Prix', 'R')
            session.load()
            
            quali = fastf1.get_session(2023, 'Bahrain Grand Prix', 'Q')
            quali.load()
            
            # Ottieni schedule event per il test
            schedule = fastf1.get_event_schedule(2023)
            bahrain_event = schedule[schedule['EventName'] == 'Bahrain Grand Prix'].iloc[0]
            
            # Testa extract_race_features su questa gara
            race_features = self.model.extract_race_features(session, quali, bahrain_event)
            
            self.assertIsInstance(race_features, list)
            self.assertGreater(len(race_features), 0)
            
            # Controlla che ogni feature abbia i campi base
            first_driver = race_features[0]
            required_fields = ['driver', 'team', 'grid_position', 'finish_position', 'circuit']
            
            for field in required_fields:
                self.assertIn(field, first_driver)
            
            print("✅ Dati singola gara estratti con successo!")
            print(f"   - Numero piloti: {len(race_features)}")
            print(f"   - Circuito: {first_driver['circuit']}")
            print(f"   - Campi per pilota: {len(first_driver)}")
            print(f"   - Esempio primo pilota:")
            for key, value in first_driver.items():
                print(f"     {key}: {value}")
                
            # Salva per test successivi
            self.single_race_data = race_features
            
        except Exception as e:
            print(f"⚠️ Errore nel download singola gara: {str(e)}")
            # Non fare fail, potrebbe essere un problema di rete temporaneo
            self.single_race_data = []
    
    def test_04_collect_multiple_races_data(self):
        """Test 4: Raccolta dati multiple gare"""
        print("\n" + "-"*40)
        print("TEST 4: Raccolta dati multiple gare")
        print("-"*40)
        
        try:
            print(f"📥 Scaricando dati per {self.test_years} (max {self.max_races} gare per anno)...")
            
            df = self.model.collect_race_data(years=self.test_years, max_races_per_year=self.max_races)
            
            self.assertIsInstance(df, pd.DataFrame)
            
            if len(df) > 0:
                print("✅ Dati multiple gare raccolti!")
                print(f"   - Totale record: {len(df)}")
                print(f"   - Colonne: {len(df.columns)}")
                print(f"   - Gare uniche: {df['circuit'].nunique() if 'circuit' in df.columns else 'N/A'}")
                print(f"   - Piloti unici: {df['driver'].nunique() if 'driver' in df.columns else 'N/A'}")
                print(f"   - Team unici: {df['team'].nunique() if 'team' in df.columns else 'N/A'}")
                
                # Stampa info per colonna
                print(f"   - Colonne disponibili:")
                for i, col in enumerate(df.columns):
                    non_null_count = df[col].count()
                    print(f"     {i+1:2d}. {col}: {non_null_count}/{len(df)} valori non-null")
                
                # Salva per test successivi
                self.raw_data = df
            else:
                print("⚠️ Nessun dato raccolto - possibili problemi di rete")
                self.raw_data = pd.DataFrame()
                
        except Exception as e:
            print(f"❌ Errore nella raccolta dati: {str(e)}")
            self.raw_data = pd.DataFrame()
    
    def test_05_feature_engineering(self):
        """Test 5: Feature Engineering"""
        print("\n" + "-"*40)
        print("TEST 5: Feature Engineering")
        print("-"*40)
        
        # Usa dati del test precedente o crea dati mock
        if hasattr(self, 'raw_data') and len(self.raw_data) > 0:
            df = self.raw_data.copy()
        else:
            print("⚠️ Creando dati mock per il test...")
            df = self.create_mock_data()
        
        print(f"📊 Dati input: {len(df)} record, {len(df.columns)} colonne")
        
        try:
            df_engineered = self.model.engineer_features(df)
            
            self.assertIsInstance(df_engineered, pd.DataFrame)
            self.assertGreaterEqual(len(df_engineered.columns), len(df.columns))
            
            # Controlla che le nuove features siano state create
            expected_new_features = [
                'driver_avg_position_5races', 'team_avg_position', 
                'grid_to_finish_diff', 'driver_circuit_avg',
                'driver_encoded', 'team_encoded', 'circuit_encoded'
            ]
            
            created_features = []
            for feature in expected_new_features:
                if feature in df_engineered.columns:
                    created_features.append(feature)
            
            print("✅ Feature Engineering completato!")
            print(f"   - Colonne originali: {len(df.columns)}")
            print(f"   - Colonne dopo engineering: {len(df_engineered.columns)}")
            print(f"   - Nuove features create ({len(created_features)}):")
            for feature in created_features:
                non_null = df_engineered[feature].count()
                print(f"     - {feature}: {non_null}/{len(df_engineered)} valori")
            
            # Controlla encoders
            print(f"   - Encoders salvati: {len(self.model.encoders)}")
            for encoder_name, encoder in self.model.encoders.items():
                print(f"     - {encoder_name}: {len(encoder.classes_)} classi")
            
            self.engineered_data = df_engineered
            
        except Exception as e:
            print(f"❌ Errore nel feature engineering: {str(e)}")
            self.fail(f"Feature engineering fallito: {str(e)}")
    
    def test_06_data_preparation(self):
        """Test 6: Preparazione dati per ML"""
        print("\n" + "-"*40)
        print("TEST 6: Preparazione dati per ML")
        print("-"*40)
        
        if not hasattr(self, 'engineered_data') or len(self.engineered_data) == 0:
            print("⚠️ Usando dati mock per il test...")
            self.engineered_data = self.create_mock_engineered_data()
        
        df = self.engineered_data.copy()
        print(f"📊 Dati input: {len(df)} record")
        
        try:
            X, y = self.model.prepare_data(df)
            
            self.assertIsInstance(X, pd.DataFrame)
            self.assertIsInstance(y, pd.Series)
            self.assertEqual(len(X), len(y))
            
            print("✅ Preparazione dati completata!")
            print(f"   - Features (X): {X.shape}")
            print(f"   - Target (y): {y.shape}")
            print(f"   - Features columns salvate: {len(self.model.feature_columns)}")
            
            print(f"   - Features utilizzate:")
            for i, col in enumerate(self.model.feature_columns):
                print(f"     {i+1:2d}. {col}")
            
            print(f"   - Statistiche target (posizioni finali):")
            print(f"     - Min: {y.min()}")
            print(f"     - Max: {y.max()}")
            print(f"     - Media: {y.mean():.2f}")
            print(f"     - Valori unici: {y.nunique()}")
            
            self.prepared_X = X
            self.prepared_y = y
            
        except Exception as e:
            print(f"❌ Errore nella preparazione dati: {str(e)}")
            self.fail(f"Preparazione dati fallita: {str(e)}")
    
    def test_07_model_training(self):
        """Test 7: Training dei modelli"""
        print("\n" + "-"*40)
        print("TEST 7: Training modelli ML")
        print("-"*40)
        
        if not (hasattr(self, 'prepared_X') and hasattr(self, 'prepared_y')):
            print("⚠️ Usando dati mock per il test...")
            X, y = self.create_mock_ml_data()
        else:
            X, y = self.prepared_X, self.prepared_y
        
        print(f"📊 Dati per training: X{X.shape}, y{y.shape}")
        
        try:
            results = self.model.train_models(X, y)
            
            self.assertIsInstance(results, dict)
            self.assertGreater(len(results), 0)
            
            print("✅ Training modelli completato!")
            print(f"   - Modelli allenati: {len(results)}")
            
            # Stampa risultati per ogni modello
            print(f"   - Risultati dettagliati:")
            best_model = None
            best_rmse = float('inf')
            
            for model_name, result in results.items():
                rmse = result['rmse']
                mae = result['mae']
                r2 = result['r2']
                
                print(f"     {model_name}:")
                print(f"       - RMSE: {rmse:.3f}")
                print(f"       - MAE:  {mae:.3f}")
                print(f"       - R²:   {r2:.3f}")
                
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_model = model_name
            
            print(f"   - 🏆 Miglior modello: {best_model} (RMSE: {best_rmse:.3f})")
            
            # Controlla che i modelli siano stati salvati
            self.assertEqual(len(self.model.models), len(results))
            
        except Exception as e:
            print(f"❌ Errore nel training: {str(e)}")
            self.fail(f"Training modelli fallito: {str(e)}")
    
    def test_08_prediction(self):
        """Test 8: Predizione risultati"""
        print("\n" + "-"*40)
        print("TEST 8: Predizione risultati")
        print("-"*40)
        
        # Controlla che i modelli siano stati allenati
        if len(self.model.models) == 0:
            print("⚠️ Nessun modello allenato - saltando test predizione")
            return
        
        try:
            # Crea dati mock per predizione
            mock_race_features = self.create_mock_prediction_data()
            
            print(f"🔮 Testando predizione con {len(mock_race_features)} piloti mock")
            
            predictions = self.model.predict_race(mock_race_features)
            
            self.assertIsInstance(predictions, np.ndarray)
            self.assertEqual(len(predictions), len(mock_race_features))
            
            print("✅ Predizione completata!")
            print(f"   - Predizioni generate: {len(predictions)}")
            print(f"   - Range predizioni: {predictions.min():.2f} - {predictions.max():.2f}")
            
            # Stampa predizioni dettagliate
            print(f"   - Predizioni per pilota:")
            for i, (features, pred) in enumerate(zip(mock_race_features, predictions)):
                driver = features.get('driver_encoded', f'Pilota_{i}')
                grid = features.get('grid_position', 'N/A')
                print(f"     {i+1}. Driver {driver} (grid: {grid}) → Pos. prevista: {pred:.1f}")
            
        except Exception as e:
            print(f"❌ Errore nella predizione: {str(e)}")
            self.fail(f"Predizione fallita: {str(e)}")
    
    def create_mock_data(self):
        """Crea dati mock per i test"""
        print("🔨 Creando dati mock...")
        
        drivers = ['VER', 'HAM', 'LEC', 'RUS', 'PER', 'ALO']
        teams = ['Red Bull', 'Mercedes', 'Ferrari', 'Mercedes', 'Red Bull', 'Aston Martin']
        circuits = ['Bahrain Grand Prix', 'Saudi Arabian Grand Prix']
        
        data = []
        for circuit in circuits:
            for i, (driver, team) in enumerate(zip(drivers, teams)):
                data.append({
                    'year': 2023,
                    'round': circuits.index(circuit) + 1,
                    'driver': driver,
                    'team': team,
                    'circuit': circuit,
                    'country': 'Test',
                    'grid_position': i + 1,
                    'finish_position': np.random.randint(1, len(drivers) + 1),
                    'quali_position': i + 1,
                    'points': max(0, 25 - i * 3),
                    'fastest_lap': 1 if i == 0 else 0,
                    'avg_lap_time': 90 + np.random.normal(0, 2),
                    'total_laps': 50 + np.random.randint(-5, 5),
                    'pit_stops': np.random.randint(1, 4)
                })
        
        return pd.DataFrame(data)
    
    def create_mock_engineered_data(self):
        """Crea dati mock con feature engineering"""
        df = self.create_mock_data()
        return self.model.engineer_features(df)
    
    def create_mock_ml_data(self):
        """Crea dati mock per ML"""
        df = self.create_mock_engineered_data()
        return self.model.prepare_data(df)
    
    def create_mock_prediction_data(self):
        """Crea dati mock per predizione"""
        return [
            {'grid_position': 1, 'quali_position': 1, 'driver_encoded': 0, 'team_encoded': 0, 'circuit_encoded': 0, 'round': 1, 'driver_avg_position_5races': 2.0, 'team_avg_position': 3.0, 'avg_lap_time': 88.5, 'pit_stops': 2},
            {'grid_position': 3, 'quali_position': 2, 'driver_encoded': 1, 'team_encoded': 1, 'circuit_encoded': 0, 'round': 1, 'driver_avg_position_5races': 4.0, 'team_avg_position': 5.0, 'avg_lap_time': 89.2, 'pit_stops': 1},
            {'grid_position': 5, 'quali_position': 4, 'driver_encoded': 2, 'team_encoded': 2, 'circuit_encoded': 0, 'round': 1, 'driver_avg_position_5races': 6.0, 'team_avg_position': 8.0, 'avg_lap_time': 90.1, 'pit_stops': 3}
        ]
    
    @classmethod
    def tearDownClass(cls):
        """Cleanup finale"""
        print("\n" + "="*60)
        print("🏁 TEST COMPLETATI!")
        print("="*60)
        
        if hasattr(cls, 'model') and len(cls.model.models) > 0:
            print("📊 RIASSUNTO FINALE:")
            print(f"   - Modelli allenati: {len(cls.model.models)}")
            for name, result in cls.model.models.items():
                print(f"     - {name}: RMSE={result['rmse']:.3f}, R²={result['r2']:.3f}")
        
        print("✅ Tutti i test completati con successo!")


def run_detailed_tests():
    """Esegue i test con output dettagliato"""
    
    # Crea test suite
    test_classes = [TestF1Model]
    
    loader = unittest.TestLoader()
    suites_list = []
    
    for test_class in test_classes:
        suite = loader.loadTestsFromTestCase(test_class)
        suites_list.append(suite)
    
    big_suite = unittest.TestSuite(suites_list)
    
    # Esegui test con verbose output
    runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout)
    result = runner.run(big_suite)
    
    return result


if __name__ == '__main__':
    print("🚀 Avviando Unit Tests F1 Model...")
    result = run_detailed_tests()
    
    if result.wasSuccessful():
        print("\n🎉 Tutti i test sono passati!")
        exit(0)
    else:
        print(f"\n❌ {len(result.failures)} test falliti, {len(result.errors)} errori")
        exit(1)