"""Neuro-symbolic fraud reasoning using Python + efficient batched Prolog."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List
from pathlib import Path
import subprocess
import tempfile
import logging

from app_config import BENEISH_MSCORE_CUTOFF, BENEISH_THRESHOLDS, FRAUD_RISK_CUTOFF

logger = logging.getLogger(__name__)


@dataclass
class SymbolicAssessment:
    beneish_m_score: float
    dechow_f_score_proxy: float
    risk_score: float
    fraud_risk: bool
    reasons: List[str]


class PrologFraudEngine:
    def __init__(self, fraud_risk_cutoff: float = FRAUD_RISK_CUTOFF) -> None:
        self.fraud_risk_cutoff = fraud_risk_cutoff
        self.rules_path = Path("rules/fraud_rules.pl").resolve()

        try:
            result = subprocess.run(
                ["swipl", "--version"],
                capture_output=True,
                text=True,
                timeout=5
            )
            logger.info("SWI-Prolog detected: %s", result.stdout.strip().split("\n")[0])
        except Exception:
            logger.warning("SWI-Prolog not available. Symbolic layer disabled.")

    # ─────────────────────────────────────────────

    def assess(self, record: Dict[str, float], anomaly_tier: str = "normal") -> SymbolicAssessment:
        reasons: List[str] = []

        beneish = self._beneish_m_score(record)
        dechow = self._dechow_proxy_score(record)

        risk = (
            0.45 * self._normalize_beneish(beneish)
            + 0.35 * dechow
            + 0.20 * self._tier_weight(anomaly_tier)
        )

        if beneish > BENEISH_MSCORE_CUTOFF:
            reasons.append(f"Beneish M-Score {beneish:.2f} exceeds threshold")

        for feature, threshold in BENEISH_THRESHOLDS.items():
            val = float(record.get(feature, 0.0))
            if val > threshold:
                reasons.append(f"{feature.upper()} elevated")

        if record.get("ch_rsst", 0.0) > 0.12:
            reasons.append("Accrual pressure high")

        if record.get("soft_assets", 0.0) > 0.65:
            reasons.append("Soft assets high")

        if anomaly_tier != "normal":
            reasons.append(f"Neural signal: {anomaly_tier}")

        return SymbolicAssessment(
            beneish_m_score=beneish,
            dechow_f_score_proxy=dechow,
            risk_score=risk,
            fraud_risk=(risk >= self.fraud_risk_cutoff),
            reasons=reasons or ["No symbolic flags"],
        )

    # ─────────────────────────────────────────────

    def assess_many(
    self,
    records: Iterable[Dict[str, float]],
    anomaly_tiers: Iterable[str],
    sample_ids: Iterable[str],
) -> List[dict]:
        records = list(records)
        tiers = list(anomaly_tiers)
        ids = list(sample_ids)
        
        # Select samples for Prolog evaluation
        candidate_idx = [
            i for i, t in enumerate(tiers) 
            if t in ("soft", "hard") or records[i].get("ch_rsst", 0) > 0.10
        ][:200]
        # candidate_idx = [i for i, t in enumerate(tiers) if t == "hard"][:200]
        
        logger.info("Running Prolog on %d high-risk samples...", len(candidate_idx))
        
        subset_records = [records[i] for i in candidate_idx]
        subset_ids = [ids[i] for i in candidate_idx]
        subset_tiers = [tiers[i] for i in candidate_idx]
        
        subset_flags = self._batched_prolog(subset_records, subset_ids, subset_tiers)
        
        flags = {sid: False for sid in ids}
        flags.update(subset_flags)
        
        results = []
        for record, tier, sid in zip(records, tiers, ids):
            assessment = self.assess(record, tier)
            if flags.get(sid, False):
                assessment.risk_score = max(assessment.risk_score, 0.85)
                assessment.fraud_risk = True
                assessment.reasons.append("Prolog rule triggered")
            results.append({
                "beneish_m_score": assessment.beneish_m_score,
                "dechow_f_score_proxy": assessment.dechow_f_score_proxy,
                "symbolic_risk_score": assessment.risk_score,
                "symbolic_fraud_flag": assessment.fraud_risk,
                "symbolic_reasons": " | ".join(assessment.reasons),
            })
        return results
    # ─────────────────────────────────────────────

    def _batched_prolog(self, records, ids, tiers):
        """Run Prolog inference on a batch of samples."""
        flags = {}
        
        NEEDED_FEATURES = ['ch_rsst', 'soft_assets']
        
        with tempfile.NamedTemporaryFile(mode="w", suffix=".pl", delete=False) as f:
            temp_path = f.name
            
            # Add discontiguous declarations
            f.write(":- discontiguous anomaly_tier/2.\n")
            f.write(":- discontiguous beneish_m_score/2.\n")
            f.write(":- discontiguous feature_value/3.\n\n")
            
            # Write facts grouped
            for record, sid, tier in zip(records, ids, tiers):
                f.write(f"anomaly_tier('{sid}', '{tier}').\n")
            f.write("\n")
            for record, sid, tier in zip(records, ids, tiers):
                score = self._beneish_m_score(record)
                f.write(f"beneish_m_score('{sid}', {score}).\n")
            f.write("\n")
            for record, sid, tier in zip(records, ids, tiers):
                for k in NEEDED_FEATURES:
                    v = record.get(k, 0.0)
                    try:
                        val = float(v)
                        if val != val:
                            continue
                        f.write(f"feature_value('{sid}', '{k}', {val}).\n")
                    except:
                        pass
            
            f.write(f"\n:- consult('{self.rules_path}').\n")
            
            # Write a simple rule that processes all queries
            f.write("\n")
            f.write("write_results(S, []) :- !.\n")
            f.write("write_results(S, [Id|Rest]) :-\n")
            f.write("    (fraud_risk(Id) -> writeln(S, '1') ; writeln(S, '0')),\n")
            f.write("    write_results(S, Rest).\n")
            f.write("\n")
            f.write(":- initialization((\n")
            f.write("    open('__out_ids__', write, S_ids),\n")
            f.write("    writeln(S_ids, '")
            f.write(','.join(ids))
            f.write("'),\n")
            f.write("    close(S_ids),\n")
            f.write("    open('__out__', write, S),\n")
            id_list = '[' + ','.join(f"'{sid}'" for sid in ids) + ']'
            f.write(f"    write_results(S, {id_list}),\n")
            f.write("    close(S),\n")
            f.write("    halt\n")
            f.write(")).\n")
        
        try:
            result = subprocess.run(
                ["swipl", "-q", "-f", temp_path],
                capture_output=True, text=True, timeout=30,
                cwd=Path(temp_path).parent
            )
            
            out_file = Path(temp_path).parent / "__out__"
            out_ids_file = Path(temp_path).parent / "__out_ids__"
            
            if out_file.exists() and out_ids_file.exists():
                ids_str = out_ids_file.read_text().strip()
                results_str = out_file.read_text().strip()
                id_list = ids_str.split(',')
                result_list = list(results_str)
                
                for sid, val in zip(id_list, result_list):
                    flags[sid] = (val == '1')
                
                out_file.unlink(missing_ok=True)
                out_ids_file.unlink(missing_ok=True)
            
        except Exception as e:
            logger.error("Prolog batch failed: %s", e)
        finally:
            Path(temp_path).unlink(missing_ok=True)
        
        return flags
        # ─────────────────────────────────────────────

    def _beneish_m_score(self, r):
        return (
            -4.84
            + 0.92 * r.get("dsri", 1)
            + 0.528 * r.get("gmi", 1)
            + 0.404 * r.get("aqi", 1)
            + 0.892 * r.get("sgi", 1)
            + 4.679 * r.get("ch_rsst", 0)
        )

    def _dechow_proxy_score(self, r):
        return min(1.0, max(0.0, 0.3 * r.get("ch_rsst", 0)))

    def _normalize_beneish(self, s):
        return max(0, min(1, (s + 5.5) / 4.5))

    def _tier_weight(self, t):
        return {"normal": 0, "soft": 0.5, "hard": 1}.get(t, 0)