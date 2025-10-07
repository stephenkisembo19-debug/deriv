import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV
import joblib
import warnings
from datetime import datetime
import os

warnings.filterwarnings('ignore')

class ConfidenceScoringSystem:
    """Advanced confidence scoring for market signals"""
    
    @staticmethod
    def calculate_technical_confidence(df, current_index):
        """Calculate confidence based on technical indicators"""
        confidence_score = 0.5  # Base confidence
        
        try:
            # RSI Confidence (30-70 range is more reliable)
            current_rsi = df.loc[current_index, 'rsi']
            if 30 <= current_rsi <= 70:
                confidence_score += 0.15
            elif current_rsi > 80 or current_rsi < 20:
                confidence_score -= 0.1
                
            # Trend Strength Confidence
            sma_10 = df.loc[current_index, 'sma_10']
            sma_50 = df.loc[current_index, 'sma_50']
            price = df.loc[current_index, 'price']
            
            # Strong trend confidence
            if (price > sma_10 > sma_50) or (price < sma_10 < sma_50):
                confidence_score += 0.15
                
            # Volatility confidence (moderate volatility is better)
            recent_volatility = df['price_change'].abs().tail(20).mean()
            if 2 < recent_volatility < 15:
                confidence_score += 0.1
            elif recent_volatility > 25:  # Too volatile
                confidence_score -= 0.1
                
            # Price position in Bollinger Bands
            if 'bb_position' in df.columns:
                bb_pos = df.loc[current_index, 'bb_position']
                if 0.3 <= bb_pos <= 0.7:  # Middle of bands
                    confidence_score += 0.05
                elif bb_pos < 0.1 or bb_pos > 0.9:  # At extremes
                    confidence_score -= 0.05
                    
        except Exception as e:
            print(f"Technical confidence calculation error: {e}")
            
        return max(0.1, min(0.9, confidence_score))
    
    @staticmethod
    def calculate_market_condition_confidence(df, current_index):
        """Confidence based on overall market conditions"""
        confidence = 0.5
        
        try:
            # Market volatility analysis
            if len(df) > 100:
                volatility_short = df['price_change'].abs().tail(50).std()
                volatility_long = df['price_change'].abs().tail(200).std()
                
                # Stable market confidence (reduced volatility)
                if volatility_short < volatility_long * 0.8:
                    confidence += 0.1
                elif volatility_short > volatility_long * 1.5:
                    confidence -= 0.1
            
            # Trend consistency
            if len(df) > 30:
                recent_trend = df['price'].tail(30).pct_change().mean()
                if abs(recent_trend) > 0.001:  # Clear trend
                    confidence += 0.05
                    
        except Exception as e:
            print(f"Market condition confidence error: {e}")
            
        return max(0.2, min(0.8, confidence))
    
    @staticmethod
    def calculate_model_confidence(model, features, current_data, prediction_proba):
        """Confidence based on model characteristics"""
        confidence = max(prediction_proba)  # Start with model probability
        
        try:
            # Feature consistency check
            feature_std = np.std(current_data)
            if feature_std < 50:  # Reasonable feature variation
                confidence += 0.05
                
            # Distance to decision boundary
            prob_distance = abs(max(prediction_proba) - 0.5)
            if prob_distance > 0.3:
                confidence += 0.1
            elif prob_distance < 0.1:
                confidence -= 0.1
                
        except Exception as e:
            print(f"Model confidence calculation error: {e}")
            
        return max(0.1, min(0.95, confidence))


class EnhancedDerivAnalyzer:
    """
    Advanced analyzer for Deriv synthetic indices with confidence scoring
    """
    
    def _init_(self, model_path='trading_model.pkl'):
        self.df = None
        self.model = None
        self.features = []
        self.confidence_system = ConfidenceScoringSystem()
        self.model_path = model_path
        self.is_trained = False
        
    def generate_enhanced_data(self, num_points=5000):
        """
        Generate realistic synthetic market data simulating Deriv's Volatility indices
        """
        np.random.seed(42)  # For reproducible results
        
        # Create more realistic price patterns with trends and mean reversion
        prices = [10000.0]  # Starting price similar to Deriv indices
        trend = 0
        volatility_regime = 1.0
        
        for i in range(num_points - 1):
            # Change trends periodically (every 200-800 points)
            if i % np.random.randint(200, 800) == 0:
                trend = np.random.normal(0, 3)  # Random trend direction
                
            # Volatility regimes (high/low volatility periods)
            if i % 1000 == 0:
                volatility_regime = np.random.choice([0.5, 1.0, 2.0])
                
            # Base volatility with random spikes
            base_volatility = 2 * volatility_regime
            volatility_spike = 1.0
            if np.random.random() < 0.05:  # 5% chance of volatility spike
                volatility_spike = 3.0
                
            # Price change with trend and volatility
            change = np.random.normal(trend, base_volatility * volatility_spike)
            
            # Mean reversion effect (prices tend to revert to ~10000)
            mean_reversion = (10000 - prices[-1]) * 0.001
            change += mean_reversion
            
            new_price = prices[-1] + change
            
            # Ensure prices stay within reasonable bounds
            if new_price < 5000:
                new_price = 5000 + abs(change)  # Bounce from lower bound
            elif new_price > 15000:
                new_price = 15000 - abs(change)  # Bounce from upper bound
                
            prices.append(new_price)
            
        # Create DataFrame
        self.df = pd.DataFrame({
            'timestamp': pd.date_range(start='2024-01-01', periods=num_points, freq='1S'),
            'price': prices
        })
        
        # Calculate technical indicators
        self.calculate_enhanced_indicators()
        
        print(f"✅ Generated {num_points} data points with realistic market patterns")
        return self.df
    
    def calculate_enhanced_indicators(self):
        """Calculate comprehensive technical indicators"""
        df = self.df
        
        # Price-based features
        df['price_change'] = df['price'].diff()
        df['price_change_pct'] = df['price'].pct_change()
        
        # Simple Moving Averages
        for window in [5, 10, 20, 50]:
            df[f'sma_{window}'] = df['price'].rolling(window=window).mean()
            df[f'ema_{window}'] = df['price'].ewm(span=window, adjust=False).mean()
        
        # Bollinger Bands
        df['bb_middle'] = df['price'].rolling(20).mean()
        bb_std = df['price'].rolling(20).std()
        df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
        df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
        df['bb_position'] = (df['price'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
        
        # RSI (Relative Strength Index)
        delta = df['price'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = df['price'].ewm(span=12, adjust=False).mean()
        exp2 = df['price'].ewm(span=26, adjust=False).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_histogram'] = df['macd'] - df['macd_signal']
        
        # Support and Resistance levels (simplified)
        df['resistance'] = df['price'].rolling(50).max()
        df['support'] = df['price'].rolling(50).min()
        df['price_vs_resistance'] = (df['price'] - df['resistance']) / df['resistance']
        df['price_vs_support'] = (df['price'] - df['support']) / df['support']
        
        # Volatility measures
        df['volatility_5'] = df['price_change'].rolling(5).std()
        df['volatility_20'] = df['price_change'].rolling(20).std()
        
        # Price acceleration (second derivative)
        df['price_acceleration'] = df['price_change'].diff()
        
        # Target variable: Will price go up in next 5 periods?
        df['target_5'] = (df['price'].shift(-5) > df['price']).astype(int)
        
        # Simulate recent model accuracy (for confidence calculation)
        df['recent_accuracy'] = 0.5 + (np.random.random(len(df)) - 0.5) * 0.3
        
        # Remove NaN values
        self.df = df.dropna()
        
        print("✅ Calculated technical indicators: SMA, EMA, RSI, MACD, Bollinger Bands")
        return self.df
    
    def prepare_features(self):
        """Prepare comprehensive feature set for machine learning"""
        if self.df is None:
            raise ValueError("No data available. Please generate data first.")
            
        # Base features
        feature_columns = [
            'sma_5', 'sma_10', 'sma_20', 'sma_50',
            'ema_5', 'ema_10', 'ema_20',
            'rsi', 'macd', 'macd_signal', 'macd_histogram',
            'bb_position', 'bb_width',
            'price_change', 'price_change_pct', 'price_acceleration',
            'volatility_5', 'volatility_20',
            'price_vs_resistance', 'price_vs_support'
        ]
        
        # Add lagged features (past prices and changes)
        for lag in [1, 2, 3, 5, 10]:
            self.df[f'price_lag_{lag}'] = self.df['price'].shift(lag)
            self.df[f'change_lag_{lag}'] = self.df['price_change'].shift(lag)
            self.df[f'change_pct_lag_{lag}'] = self.df['price_change_pct'].shift(lag)
            
            feature_columns.extend([
                f'price_lag_{lag}', 
                f'change_lag_{lag}', 
                f'change_pct_lag_{lag}'
            ])
        
        # Add rolling statistics
        for window in [5, 10]:
            self.df[f'rolling_mean_{window}'] = self.df['price'].rolling(window).mean()
            self.df[f'rolling_std_{window}'] = self.df['price'].rolling(window).std()
            feature_columns.extend([f'rolling_mean_{window}', f'rolling_std_{window}'])
        
        # Remove any remaining NaN values
        self.df = self.df.dropna()
        self.features = [f for f in feature_columns if f in self.df.columns]
        
        print(f"✅ Prepared {len(self.features)} features for machine learning")
        return self.df, self.features
    
    def train_model(self, save_model=True):
        """Train the prediction model with confidence calibration"""
        if self.df is None:
            self.generate_enhanced_data(3000)
            
        df, features = self.prepare_features()
        self.features = features
        
        if len(df) < 100:
            raise ValueError("Not enough data for training. Need at least 100 data points.")
        
        # Features and target
        X = df[features]
        y = df['target_5']  # Predict if price will be up in 5 periods
        
        # Time-based split (more realistic than random split)
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        print(f"📊 Training on {len(X_train)} samples, testing on {len(X_test)} samples")
        
        # Base model
        base_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=20,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=-1
        )
        
        # Calibrated classifier for better probability estimates
        self.model = CalibratedClassifierCV(
            base_model, 
            method='isotonic', 
            cv=3,
            n_jobs=-1
        )
        
        # Train model
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Evaluate model
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)
        
        print(f"✅ Model training completed:")
        print(f"   Training Accuracy: {train_score:.3f}")
        print(f"   Testing Accuracy: {test_score:.3f}")
        
        # Save model if requested
        if save_model:
            self.save_model()
            
        return self.model
    
    def get_signal(self):
        """
        Get current trading signal with comprehensive confidence scoring
        Returns: Dictionary with signal details and confidence metrics
        """
        if not self.is_trained or self.model is None:
            raise ValueError("Model not trained. Please call train_model() first.")
            
        if self.df is None or len(self.df) == 0:
            raise ValueError("No data available. Please generate data first.")
        
        # Get the most recent data point
        current_index = self.df.index[-1]
        current_data = self.df[self.features].iloc[-1].values
        
        # Model prediction
        prediction = self.model.predict([current_data])[0]
        prediction_proba = self.model.predict_proba([current_data])[0]
        model_confidence = max(prediction_proba)
        
        # Calculate multi-factor confidence scores
        technical_conf = self.confidence_system.calculate_technical_confidence(
            self.df, current_index
        )
        
        market_conf = self.confidence_system.calculate_market_condition_confidence(
            self.df, current_index
        )
        
        model_conf = self.confidence_system.calculate_model_confidence(
            self.model, self.features, current_data, prediction_proba
        )
        
        # Weighted final confidence (adjust weights based on importance)
        weights = {'technical': 0.35, 'market': 0.25, 'model': 0.40}
        final_confidence = (
            technical_conf * weights['technical'] +
            market_conf * weights['market'] +
            model_conf * weights['model']
        )
        
        # Determine confidence category
        if final_confidence >= 0.7:
            confidence_category = "HIGH"
            signal_strength = "STRONG"
        elif final_confidence >= 0.6:
            confidence_category = "MEDIUM" 
            signal_strength = "MODERATE"
        else:
            confidence_category = "LOW"
            signal_strength = "WEAK"
        
        # Create result dictionary
        result = {
            'signal': 'BUY' if prediction == 1 else 'SELL',
            'direction': 'UP' if prediction == 1 else 'DOWN',
            'final_confidence': round(final_confidence, 3),
            'confidence_category': confidence_category,
            'signal_strength': signal_strength,
            'probability_up': round(prediction_proba[1], 3),
            'probability_down': round(prediction_proba[0], 3),
            'confidence_breakdown': {
                'technical_confidence': round(technical_conf, 3),
                'market_condition_confidence': round(market_conf, 3),
                'model_confidence': round(model_conf, 3)
            },
            'current_price': round(self.df.loc[current_index, 'price'], 2),
            'timestamp': datetime.now().isoformat(),
            'model_accuracy': round(model_confidence, 3)
        }
        
        return result
    
    def save_model(self, filename=None):
        """Save the trained model to disk"""
        if filename is None:
            filename = self.model_path
            
        if self.model is None:
            raise ValueError("No model to save. Please train the model first.")
            
        model_data = {
            'model': self.model,
            'features': self.features,
            'metadata': {
                'trained_at': datetime.now().isoformat(),
                'feature_count': len(self.features),
                'model_type': 'CalibratedRandomForest'
            }
        }
        
        joblib.dump(model_data, filename)
        print(f"✅ Model saved to {filename}")
        
    def load_model(self, filename=None):
        """Load a trained model from disk"""
        if filename is None:
            filename = self.model_path
            
        try:
            model_data = joblib.load(filename)
            self.model = model_data['model']
            self.features = model_data['features']
            self.is_trained = True
            
            print(f"✅ Model loaded from {filename}")
            print(f"   Features: {len(self.features)}")
            print(f"   Model type: {model_data['metadata']['model_type']}")
            print(f"   Trained at: {model_data['metadata']['trained_at']}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False
    
    def plot_analysis(self, num_points=100):
        """Create analysis plots for recent data"""
        if self.df is None:
            print("No data available for plotting")
            return
            
        # Get recent data
        recent_data = self.df.tail(num_points)
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Price and moving averages
        axes[0,0].plot(recent_data['timestamp'], recent_data['price'], label='Price', linewidth=2)
        axes[0,0].plot(recent_data['timestamp'], recent_data['sma_10'], label='SMA 10', alpha=0.7)
        axes[0,0].plot(recent_data['timestamp'], recent_data['sma_50'], label='SMA 50', alpha=0.7)
        axes[0,0].set_title('Price and Moving Averages')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
        
        # RSI
        axes[0,1].plot(recent_data['timestamp'], recent_data['rsi'], color='orange', linewidth=2)
        axes[0,1].axhline(70, color='r', linestyle='--', alpha=0.3, label='Overbought')
        axes[0,1].axhline(30, color='g', linestyle='--', alpha=0.3, label='Oversold')
        axes[0,1].set_title('RSI Indicator')
        axes[0,1].set_ylim(0, 100)
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)
        
        # MACD
        axes[1,0].plot(recent_data['timestamp'], recent_data['macd'], label='MACD', linewidth=2)
        axes[1,0].plot(recent_data['timestamp'], recent_data['macd_signal'], label='Signal', linewidth=2)
        axes[1,0].bar(recent_data['timestamp'], recent_data['macd_histogram'], 
                     alpha=0.3, label='Histogram')
        axes[1,0].set_title('MACD')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
        
        # Volatility
        axes[1,1].plot(recent_data['timestamp'], recent_data['volatility_20'], 
                      color='purple', linewidth=2)
        axes[1,1].set_title('20-Period Volatility')
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return fig


# Utility function for quick testing
def test_analyzer():
    """Test the analyzer with a simple example"""
    print("🧪 Testing Deriv Analyzer...")
    
    analyzer = EnhancedDerivAnalyzer()
    
    # Generate data
    print("📊 Generating market data...")
    analyzer.generate_enhanced_data(2000)
    
    # Train model
    print("🤖 Training prediction model...")
    analyzer.train_model()
    
    # Get signal
    print("🎯 Getting trading signal...")
    signal = analyzer.get_signal()
    
    print("\n" + "="*50)
    print("TRADING SIGNAL RESULTS")
    print("="*50)
    print(f"Signal: {signal['signal']} ({signal['direction']})")
    print(f"Confidence: {signal['final_confidence']} ({signal['confidence_category']})")
    print(f"UP Probability: {signal['probability_up']:.1%}")
    print(f"DOWN Probability: {signal['probability_down']:.1%}")
    print(f"Current Price: {signal['current_price']}")
    print("\nConfidence Breakdown:")
    for factor, score in signal['confidence_breakdown'].items():
        print(f"  - {factor.replace('_', ' ').title()}: {score}")
    
    return analyzer, signal


if _name_ == "_main_":
    # Run test if file is executed directly
    test_analyzer()