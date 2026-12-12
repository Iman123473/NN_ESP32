# Neural Network on ESP32 (Pure C++)

A small neural network that **trains and tests entirely on an ESP32**, written from scratch in Arduino C++ with no ML library.

## Overview

- **Data:** heart-rate-related dataset, 150 samples x 10 features (120 train / 30 test). It is stored in the program, not read from a live sensor.
- **Network:** 10 inputs -> 3 -> 3 -> 3 outputs (softmax)
- **Activation:** Tunnel Diode Activation Function (TDAF), written by hand with its derivative
- **Training:** cross-entropy loss, gradient descent (lr = 0.1), 400 iterations, all on the ESP32
- **Output:** predictions on the Serial Monitor (115200 baud) and train/test accuracy on a 16x2 LCD

Forward pass, backpropagation, softmax, weight initialization and accuracy are all implemented manually in `src/main.cpp`.

## Hardware

- ESP32 DOIT DevKit V1
- 16x2 I2C LCD (address `0x27`): SDA to GPIO 21, SCL to GPIO 22

No board? Use the Wokwi simulator (`diagram.json` and `wokwi.toml` are included).

## Run it

1. Install VS Code with the **PlatformIO** extension.
2. `git clone https://github.com/Iman123473/NN_ESP32.git` and open the folder.
3. Upload to the ESP32, then open the Serial Monitor at **115200** baud.

## Try it yourself

- Change the hidden layer sizes (`H1`, `H2`) or the learning rate (`lr`) and compare accuracy.
- Replace TDAF with ReLU or sigmoid (remember the derivative).
- Time `trainNN()` with `millis()`.

## Built with

ESP32 (Arduino) | PlatformIO | LiquidCrystal_I2C | Wokwi
