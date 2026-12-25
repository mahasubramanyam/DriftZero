// Client-side fallback inference engine. Mirrors the transparent drivers in
// src/generate_data.py / api/main.py, so the Vercel demo works even when the
// backend container is asleep. Marked clearly in the UI as "demo engine".
export function scoreCustomer(c) {
  let z = -1.55;
  const factors = [];
  const add = (name, pts, impact, why) => { z += pts; factors.push({ name, pts, impact, why }); };

  if (c.contract_type === "Month-to-month") add("Month-to-month contract", 1.15, "high", "No lock-in — easiest to leave");
  else if (c.contract_type === "Two year") add("Two-year contract", -0.85, "medium", "Locked in — loyal");
  z += 0.011 * c.monthly_spend;
  if (c.monthly_spend > 120) factors.push({ name: "High monthly spend", pts: 0.011 * c.monthly_spend, impact: "high", why: `$${c.monthly_spend}/mo feels expensive` });
  add(`${c.support_tickets} support tickets`, 0.16 * c.support_tickets, c.support_tickets >= 5 ? "high" : "medium", "Frustration signal");
  z += 0.22 * c.late_payments;
  if (c.late_payments >= 3) factors.push({ name: "Frequent late payments", pts: 0.22 * c.late_payments, impact: "high", why: "Payment stress predicts churn" });
  z += -0.028 * c.tenure_months;
  if (c.tenure_months < 6) factors.push({ name: "New customer", pts: -0.028 * c.tenure_months, impact: "medium", why: "Haven't built loyalty yet" });
  z += -0.55 * (c.satisfaction_score - 3);
  if (c.satisfaction_score <= 2) factors.push({ name: "Low satisfaction", pts: -0.55 * (c.satisfaction_score - 3), impact: "high", why: "Unhappy customers leave" });
  z += -0.10 * c.num_products;
  if (c.num_products >= 4) factors.push({ name: "Deeply embedded", pts: -0.10 * c.num_products, impact: "medium", why: "Many products = high switching cost" });
  if (c.internet_service === "Fiber optic") factors.push({ name: "Fiber optic service", pts: 0.15, impact: "medium", why: "Premium tier, price-sensitive" });

  const p = 1 / (1 + Math.exp(-z));
  const sorted = factors.filter(f => f.pts > 0.05).sort((a, b) => b.pts - a.pts).slice(0, 4);
  return { probability: p, risk: p >= 0.65 ? "High" : p >= 0.35 ? "Medium" : "Low", factors: sorted };
}
