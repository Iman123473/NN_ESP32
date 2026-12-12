#include <Arduino.h>
#include <Wire.h>
#include <LiquidCrystal_I2C.h>
#include <math.h>

/* ================= LCD ================= */
LiquidCrystal_I2C lcd(0x27, 16, 2);

/* =================== SETTINGS =================== */
const int M = 150;
const int INPUTS = 10;
const int H1 = 3;
const int H2 = 3;
const int OUT = 3;

const int m_train = 120;
const int m_test  = 30;

/* ============ DATASET ============ */
#include "dataset_hr_150x10.h"

/* ============ SHUFFLE ============ */
void shuffleDataset() {
  for (int i = M - 1; i > 0; --i) {
    int j = random(0, i + 1);     // [0, i]
    for (int k = 0; k < INPUTS; ++k) {
      float tmp = X[i][k];
      X[i][k] = X[j][k];
      X[j][k] = tmp;
    }
    int ty = y[i];
    y[i] = y[j];
    y[j] = ty;
  }
}

/* ======= Prototypes ======= */
void forward_softmax_probs(int i, float out[3]);
float computeAccuracy(int i0, int i1_exclusive);

/* ======= Small helpers ======= */
float train_acc = 0.0f, test_acc = 0.0f;
int argmax3(const float p[3]) { int k=0; if(p[1] > p[k]) k=1; if(p[2] > p[k]) k=2; return k; }

/* =====================================================
   TDAF Activation
   ===================================================== */
static const float a     = 1.6f;
static const float alpha = 0.0f;
static const float eta   = 3.0f;
static const float c     = 0.0f;
static const float n1    = 1.0f;
static const float d     = 0.50f;

static inline float sigmoidf_stable(float x) {
  if (x >= 0.0f) { float z = expf(-x); return 1.0f / (1.0f + z); }
  else           { float z = expf(x);  return z / (1.0f + z); }
}

float tunnel_diode(float V) {
  float A = alpha + eta * V;
  float B = alpha - eta * V;
  float log_term = logf(1.0f + expf(A)) - logf(1.0f + expf(B));
  float u = (c - n1 * V) / d;
  float arctan_term = (PI / 2.0f) + atanf(u);
  return a * log_term * arctan_term;
}

float tunnel_diode_derivative(float V) {
  float A = alpha + eta * V;
  float B = alpha - eta * V;
  float g = logf(1.0f + expf(A)) - logf(1.0f + expf(B));
  float g_prime = eta * (sigmoidf_stable(A) + sigmoidf_stable(B));
  float u = (c - n1 * V) / d;
  float h = (PI / 2.0f) + atanf(u);
  float denom = (d*d) + (c - n1*V)*(c - n1*V);
  float h_prime = -(n1 * d) / denom;
  return a * (g_prime * h + g * h_prime);
}

/* =====================================================
   SOFTMAX
   ===================================================== */
void softmax(float z[], float out[], int n) {
  float maxV = z[0];
  for (int i = 1; i < n; i++) if (z[i] > maxV) maxV = z[i];
  float sum = 0;
  for (int i = 0; i < n; i++) sum += expf(z[i] - maxV);
  float inv = 1.0f / (sum + 1e-12f);
  for (int i = 0; i < n; i++) out[i] = expf(z[i] - maxV) * inv;
}

/* =====================================================
   MODEL PARAMETERS
   ===================================================== */
float W1[H1][INPUTS];  float b1[H1];
float W2[H2][H1];      float b2[H2];
float W3[OUT][H2];     float b3[OUT];

float lr = 0.1f;
int   iterations = 400;

/* ======= Wide uniform initializer (TDAF-friendly) ======= */
float rndWide() { return (float)random(-80, 80) / 100.0f; }  // [-0.8, +0.8]

/* =====================================================
   FORWARD UTILITY
   ===================================================== */
void forward_softmax_probs(int i, float out[3]) {
  float z1[H1], a1[H1], z2[H2], a2[H2], z3[OUT];

  for (int h=0; h<H1; h++) {
    float s = b1[h];
    for (int j=0; j<INPUTS; j++) s += W1[h][j] * X[i][j];
    z1[h] = s; a1[h] = tunnel_diode(s);
  }
  for (int h=0; h<H2; h++) {
    float s = b2[h];
    for (int j=0; j<H1; j++) s += W2[h][j] * a1[j];
    z2[h] = s; a2[h] = tunnel_diode(s);
  }
  for (int o=0; o<OUT; o++) {
    float s = b3[o];
    for (int j=0; j<H2; j++) s += W3[o][j] * a2[j];
    z3[o] = s;
  }
  softmax(z3, out, OUT);
}

/* =====================================================
   Accuracy
   ===================================================== */
float computeAccuracy(int i0, int i1_exclusive) {
  int correct = 0;
  for (int i = i0; i < i1_exclusive; ++i) {
    float p[3]; forward_softmax_probs(i, p);
    if (argmax3(p) == y[i]) correct++;
  }
  return 100.0f * (correct / float(i1_exclusive - i0));
}

/* =====================================================
   TRAINING
   ===================================================== */
void trainNN() {
  Serial.println("Training Started...\n");

  for (int iter = 0; iter < iterations; iter++) {
    float cost = 0.0f;

    float dW1[H1][INPUTS] = {0};
    float dW2[H2][H1]     = {0};
    float dW3[OUT][H2]    = {0};
    float db1_[H1] = {0}, db2_[H2] = {0}, db3_[OUT] = {0};

    for (int idx = 0; idx < m_train; idx++) {
      float z1[H1], a1[H1];
      for (int h=0; h<H1; h++) {
        float s = b1[h];
        for (int i=0; i<INPUTS; i++) s += W1[h][i] * X[idx][i];
        z1[h] = s; a1[h] = tunnel_diode(s);
      }
      
      float z2[H2], a2[H2];
      for (int h=0; h<H2; h++) {
        float s = b2[h];
        for (int i=0; i<H1; i++) s += W2[h][i] * a1[i];
        z2[h] = s; a2[h] = tunnel_diode(s);
      }
      
      float z3[OUT];
      for (int o=0; o<OUT; o++) {
        float s = b3[o];
        for (int i=0; i<H2; i++) s += W3[o][i] * a2[i];
        z3[o] = s;
      }

      float y_hat[OUT];
      softmax(z3, y_hat, OUT);
      cost += -logf(y_hat[y[idx]] + 1e-8f);

      float dz3[OUT];
      for (int o=0; o<OUT; o++) {
        dz3[o] = y_hat[o] - ((y[idx] == o) ? 1.0f : 0.0f);
        db3_[o] += dz3[o];
        for (int j=0; j<H2; j++) dW3[o][j] += dz3[o] * a2[j];
      }

      float dA2[H2] = {0};
      for (int o=0; o<OUT; o++)
        for (int j=0; j<H2; j++)
          dA2[j] += W3[o][j] * dz3[o];

      float dz2_[H2];
      for (int h=0; h<H2; h++) {
        dz2_[h] = dA2[h] * tunnel_diode_derivative(z2[h]);
        db2_[h] += dz2_[h];
        for (int j=0; j<H1; j++) dW2[h][j] += dz2_[h] * a1[j];
      }

      float dA1[H1] = {0};
      for (int h=0; h<H2; h++)
        for (int j=0; j<H1; j++)
          dA1[j] += W2[h][j] * dz2_[h];

      float dz1_[H1];
      for (int h=0; h<H1; h++) {
        dz1_[h] = dA1[h] * tunnel_diode_derivative(z1[h]);
        db1_[h] += dz1_[h];
        for (int j=0; j<INPUTS; j++) dW1[h][j] += dz1_[h] * X[idx][j];
      }
    }

    float inv = 1.0f / m_train;
    for (int h=0; h<H1; h++) { b1[h] -= lr * (db1_[h] * inv); for (int j=0; j<INPUTS; j++) W1[h][j] -= lr * (dW1[h][j] * inv); }
    for (int h=0; h<H2; h++) { b2[h] -= lr * (db2_[h] * inv); for (int j=0; j<H1;    j++) W2[h][j] -= lr * (dW2[h][j] * inv); }
    for (int o=0; o<OUT;  o++) { b3[o] -= lr * (db3_[o] * inv); for (int j=0; j<H2;    j++) W3[o][j] -= lr * (dW3[o][j] * inv); }

    if (iter % 100 == 0) {
      Serial.print("Iter "); Serial.print(iter);
      Serial.print(" | CE Loss = "); Serial.println(cost * inv, 6);
    }
  }

  train_acc = computeAccuracy(0, m_train);
  Serial.print("Train Accuracy = "); Serial.print(train_acc,1); Serial.println("%");
}

/* =====================================================
   TESTING
   ===================================================== */
void testNetwork() {
  int correct = 0;
  Serial.println("\nTesting on last 30 samples:\n");

  for (int i = m_train; i < M; i++) {
    float p[3]; forward_softmax_probs(i, p);
    int pred = argmax3(p);
    if (pred == y[i]) correct++;

    Serial.print("Sample "); Serial.print(i);
    Serial.print(" | Pred = "); Serial.print(pred);
    Serial.print(" | Actual = "); Serial.println(y[i]);
  }

  test_acc = (correct / (float)m_test) * 100.0f;
  Serial.print("\nFinal Test Accuracy = "); Serial.print(test_acc,1); Serial.println("%");

  lcd.clear();
  lcd.setCursor(0,0); lcd.print("Tr:"); lcd.print(train_acc,1); lcd.print(" Te:"); lcd.print(test_acc,1);
  lcd.setCursor(0,1); lcd.print("Train Done");
}

/* =====================================================
   SETUP
   ===================================================== */
void setup() {
  Serial.begin(115200);
  Wire.begin(21,22);

  lcd.init();
  lcd.backlight();
  lcd.print("NN Training");

  randomSeed(analogRead(A0));     // same split every run (fair)
  shuffleDataset();     // randomize rows before train/test split

  // === Bias Fix for TDAF (Step‑2) ===
  for (int h=0; h<H1; h++) b1[h] = 0.01f;
  for (int h=0; h<H2; h++) b2[h] = 0.01f;

  // ---- TDAF-friendly wide init ----
  for (int h=0; h<H1; h++) { b1[h] = 0.0f; for (int j=0; j<INPUTS; j++) W1[h][j] = rndWide(); }
  for (int h=0; h<H2; h++) { b2[h] = 0.0f; for (int j=0; j<H1;    j++) W2[h][j] = rndWide(); }
  for (int o=0; o<OUT;  o++) { b3[o] = 0.0f; for (int j=0; j<H2;    j++) W3[o][j] = rndWide(); }

  trainNN();
  testNetwork();
}

void loop(){}

#include "dataset_hr_150x10_impl.inc"