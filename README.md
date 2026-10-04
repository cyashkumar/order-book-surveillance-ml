# ⚡ L2 Market Surveillance & Microstructure Analytics Engine

> A high-performance, real-time Level 2 (L2) crypto market surveillance and machine learning-based anomaly detection platform built for BTC/USDT. 

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red?style=for-the-badge&logo=streamlit&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-ML-success?style=for-the-badge)
![Polars](https://img.shields.io/badge/Polars-Data_Engine-orange?style=for-the-badge&logo=polars&logoColor=white)

---

## 🚀 Overview
Modern high-frequency trading (HFT) and institutional risk desks require real-time visibility into order book microstructures to detect liquidity walls, spoofing, and imminent mid-price directional shifts. 

This project implements an **end-to-end institutional-grade market surveillance pipeline**—from live WebSocket ingestion of Binance L2 depth data to advanced feature engineering, gradient-boosted classification, and a glassmorphism-styled interactive Streamlit terminal featuring a **Bookmap-style depth liquidity heatmap**.

---

## 🏛️ System Architecture & Workflow

```text
 [Binance L2 WebSocket Feed] 
             │ (100ms Depth Stream)
             ▼
 [Real-Time Feature Engineering] ──► (Relative Spreads, Volume Deltas, Rolling OBI Mean/Std)
             │
             ▼
 [LightGBM ML Inference Engine] ──► (Statistical Guardrails & Confidence Thresholding ≥ 60%)
             │
             ▼
 [Streamlit Fintech Dashboard]  ──► (Dual-Axis Price/OBI Chart & Live Bookmap Depth Heatmap)
 