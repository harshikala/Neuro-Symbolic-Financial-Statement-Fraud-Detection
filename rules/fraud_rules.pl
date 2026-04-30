% Fixed Prolog Rules (PySwip compatible)

hard_anomaly(Sample) :-
    anomaly_tier(Sample, 'hard').

soft_anomaly(Sample) :-
    anomaly_tier(Sample, 'soft').

beneish_flag(Sample) :-
    beneish_m_score(Sample, Score),
    Score > -3.0.

accrual_pressure(Sample) :-
    feature_value(Sample, 'ch_rsst', Value),
    Value > 0.10.

soft_assets_flag(Sample) :-
    feature_value(Sample, 'soft_assets', Value),
    Value > 0.60.

fraud_risk(Sample) :-
    beneish_flag(Sample),
    accrual_pressure(Sample).

fraud_risk(Sample) :-
    beneish_flag(Sample),
    soft_assets_flag(Sample),
    hard_anomaly(Sample).

fraud_risk(Sample) :-
    anomaly_tier(Sample, 'hard').