anomaly_tier('15414_2001', 'normal').
anomaly_tier('119513_2011', 'normal').
anomaly_tier('63572_2005', 'normal').
anomaly_tier('19731_2006', 'normal').
anomaly_tier('13016_1996', 'normal').
anomaly_tier('25631_2000', 'normal').
anomaly_tier('14524_2001', 'normal').
anomaly_tier('121197_2007', 'normal').
anomaly_tier('25132_1997', 'normal').
anomaly_tier('21506_1996', 'normal').
anomaly_tier('25000_1997', 'normal').
anomaly_tier('64583_1999', 'normal').
anomaly_tier('5422_1996', 'normal').
anomaly_tier('1327_1999', 'normal').
anomaly_tier('30671_2005', 'normal').
anomaly_tier('15203_1993', 'normal').
anomaly_tier('63559_2004', 'normal').
anomaly_tier('114202_2005', 'normal').
anomaly_tier('1327_2005', 'normal').
anomaly_tier('19807_2001', 'normal').
beneish_m_score('15414_2001', -0.039395103305188695).
beneish_m_score('119513_2011', 9.851530059736694).
beneish_m_score('63572_2005', -0.03226535423014232).
beneish_m_score('19731_2006', 1.782748280189686).
beneish_m_score('13016_1996', -1.3460977116220436).
beneish_m_score('25631_2000', -0.0745987300619626).
beneish_m_score('14524_2001', 10.19713279546724).
beneish_m_score('121197_2007', -1.3352049346189723).
beneish_m_score('25132_1997', -0.1041415226015141).
beneish_m_score('21506_1996', -0.5663845865101533).
beneish_m_score('25000_1997', 0.3458163929139372).
beneish_m_score('64583_1999', -0.7175533715662263).
beneish_m_score('5422_1996', -1.63938095546669).
beneish_m_score('1327_1999', 1.8783452024834155).
beneish_m_score('30671_2005', -1.3999089609589164).
beneish_m_score('15203_1993', -0.7124768370027961).
beneish_m_score('63559_2004', -1.3187357733533231).
beneish_m_score('114202_2005', -0.9097469763181083).
beneish_m_score('1327_2005', -1.6767665078323146).
beneish_m_score('19807_2001', 0.5740983305698937).
feature_value('15414_2001', 'ch_rsst', 0.180206347).
feature_value('15414_2001', 'soft_assets', 0.321350191).
feature_value('119513_2011', 'ch_rsst', 0.198052781).
feature_value('119513_2011', 'soft_assets', 0.016208473).
feature_value('63572_2005', 'ch_rsst', 0.180183458).
feature_value('63572_2005', 'soft_assets', 0.536501873).
feature_value('19731_2006', 'ch_rsst', 0.850384282).
feature_value('19731_2006', 'soft_assets', 0.627219849).
feature_value('13016_1996', 'ch_rsst', 0.114533177).
feature_value('13016_1996', 'soft_assets', 0.295802622).
feature_value('25631_2000', 'ch_rsst', 0.373300229).
feature_value('25631_2000', 'soft_assets', 0.38809066).
feature_value('14524_2001', 'ch_rsst', 0.569210595).
feature_value('14524_2001', 'soft_assets', 0.526848683).
feature_value('121197_2007', 'ch_rsst', 0.112534512).
feature_value('121197_2007', 'soft_assets', 0.936569709).
feature_value('25132_1997', 'ch_rsst', 0.361136902).
feature_value('25132_1997', 'soft_assets', 0.934678114).
feature_value('21506_1996', 'ch_rsst', 0.246711154).
feature_value('21506_1996', 'soft_assets', 0.385041087).
feature_value('25000_1997', 'ch_rsst', 0.171957956).
feature_value('25000_1997', 'soft_assets', 0.86228504).
feature_value('64583_1999', 'ch_rsst', 0.105194452).
feature_value('64583_1999', 'soft_assets', 0.168769367).
feature_value('5422_1996', 'ch_rsst', 0.216641369).
feature_value('5422_1996', 'soft_assets', 0.950939457).
feature_value('1327_1999', 'ch_rsst', 0.758286972).
feature_value('1327_1999', 'soft_assets', 0.201042825).
feature_value('30671_2005', 'ch_rsst', 0.111356346).
feature_value('30671_2005', 'soft_assets', 0.709032995).
feature_value('15203_1993', 'ch_rsst', 0.302518663).
feature_value('15203_1993', 'soft_assets', 0.84076175).
feature_value('63559_2004', 'ch_rsst', 0.232161491).
feature_value('63559_2004', 'soft_assets', 0.708485404).
feature_value('114202_2005', 'ch_rsst', 0.202931229).
feature_value('114202_2005', 'soft_assets', 0.922237381).
feature_value('1327_2005', 'ch_rsst', 0.108593176).
feature_value('1327_2005', 'soft_assets', 0.680035156).
feature_value('19807_2001', 'ch_rsst', 0.184710351).
feature_value('19807_2001', 'soft_assets', 0.577274158).
:- consult('/Volumes/Projects/Neuro-Symbolic-Financial-Statement-Fraud-Detection-main/rules/fraud_rules.pl').
:- initialization((
    open('__out__', write, S),
    (fraud_risk('15414_2001') -> writeln(S, '15414_2001:1') ; writeln(S, '15414_2001:0')),
    (fraud_risk('119513_2011') -> writeln(S, '119513_2011:1') ; writeln(S, '119513_2011:0')),
    (fraud_risk('63572_2005') -> writeln(S, '63572_2005:1') ; writeln(S, '63572_2005:0')),
    (fraud_risk('19731_2006') -> writeln(S, '19731_2006:1') ; writeln(S, '19731_2006:0')),
    (fraud_risk('13016_1996') -> writeln(S, '13016_1996:1') ; writeln(S, '13016_1996:0')),
    (fraud_risk('25631_2000') -> writeln(S, '25631_2000:1') ; writeln(S, '25631_2000:0')),
    (fraud_risk('14524_2001') -> writeln(S, '14524_2001:1') ; writeln(S, '14524_2001:0')),
    (fraud_risk('121197_2007') -> writeln(S, '121197_2007:1') ; writeln(S, '121197_2007:0')),
    (fraud_risk('25132_1997') -> writeln(S, '25132_1997:1') ; writeln(S, '25132_1997:0')),
    (fraud_risk('21506_1996') -> writeln(S, '21506_1996:1') ; writeln(S, '21506_1996:0')),
    (fraud_risk('25000_1997') -> writeln(S, '25000_1997:1') ; writeln(S, '25000_1997:0')),
    (fraud_risk('64583_1999') -> writeln(S, '64583_1999:1') ; writeln(S, '64583_1999:0')),
    (fraud_risk('5422_1996') -> writeln(S, '5422_1996:1') ; writeln(S, '5422_1996:0')),
    (fraud_risk('1327_1999') -> writeln(S, '1327_1999:1') ; writeln(S, '1327_1999:0')),
    (fraud_risk('30671_2005') -> writeln(S, '30671_2005:1') ; writeln(S, '30671_2005:0')),
    (fraud_risk('15203_1993') -> writeln(S, '15203_1993:1') ; writeln(S, '15203_1993:0')),
    (fraud_risk('63559_2004') -> writeln(S, '63559_2004:1') ; writeln(S, '63559_2004:0')),
    (fraud_risk('114202_2005') -> writeln(S, '114202_2005:1') ; writeln(S, '114202_2005:0')),
    (fraud_risk('1327_2005') -> writeln(S, '1327_2005:1') ; writeln(S, '1327_2005:0')),
    (fraud_risk('19807_2001') -> writeln(S, '19807_2001:1') ; writeln(S, '19807_2001:0'))
    close(S),
    halt
)).
