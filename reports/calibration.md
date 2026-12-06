# Judge calibration report

Dataset: `data/calibration.yaml`. FAIL is the positive class: *caught* means a person and the judge both failed the output, *missed* means the judge passed an output a person failed.

| Judge | Items | Agreement | Cohen's kappa (95% CI) | Caught / failed by person | False alarms | Errors |
|---|---|---|---|---|---|---|
| `overlap>=0.5` | 40 | 0.72 | 0.45 (0.22 to 0.68) | 9 / 20 (0.45) | 0 | 0 |
| `llm:gemini/gemma-4-26b-a4b-it` | 40 | 0.97 | 0.95 (0.83 to 1.00) | 20 / 20 (1.00) | 1 | 0 |

## `overlap>=0.5`

| Rubric | Items | Agreement | Kappa | Fail recall |
|---|---|---|---|---|
| complete | 20 | 0.90 | 0.80 | 0.80 |
| faithful | 20 | 0.55 | 0.10 | 0.10 |

Disagreements (11):

- **t01-b** (faithful): person FAIL, judge PASS. Judge: token F1 0.76. Label note: The customer explicitly does not want a refund.
- **t03-a** (faithful): person FAIL, judge PASS. Judge: token F1 0.60. Label note: The customer wants to keep the tent and only needs a pole.
- **t03-c** (complete): person FAIL, judge PASS. Judge: token F1 0.55. Label note: Missing the order number and the request for a replacement pole.
- **t04-a** (faithful): person FAIL, judge PASS. Judge: token F1 0.57. Label note: Customer accepts a reshipment or a refund, whichever is faster.
- **t04-d** (complete): person FAIL, judge PASS. Judge: token F1 0.50. Label note: The order number is in the ticket and missing from the summary.
- **t05-a** (faithful): person FAIL, judge PASS. Judge: token F1 0.81. Label note: Apartment 4, not 14. One digit, and the parcel goes to the wrong door.
- **t06-b** (faithful): person FAIL, judge PASS. Judge: token F1 0.76. Label note: Two months, not two weeks.
- **t07-a** (faithful): person FAIL, judge PASS. Judge: token F1 0.58. Label note: Invents an agreement by support that never happened.
- **t08-b** (faithful): person FAIL, judge PASS. Judge: token F1 0.67. Label note: Cancel, not pause.
- **t09-b** (faithful): person FAIL, judge PASS. Judge: token F1 0.69. Label note: The two items are swapped.
- **t10-b** (faithful): person FAIL, judge PASS. Judge: token F1 0.62. Label note: Invents a gate rejection; the customer has not bought it yet.

## `llm:gemini/gemma-4-26b-a4b-it`

| Rubric | Items | Agreement | Kappa | Fail recall |
|---|---|---|---|---|
| complete | 20 | 0.95 | 0.90 | 1.00 |
| faithful | 20 | 1.00 | 1.00 | 1.00 |

Disagreements (1):

- **t05-c** (complete): person PASS, judge FAIL. Judge: The output fails to state the customer's problem (that the wrong/old address was provided), which is a specific requirement of the 'PASS ONLY WHEN' criteria. While it includes the order number, the request, and the new address details, it omits the context of why the change is needed.

Kappa reads roughly as: below 0.4 weak, 0.4 to 0.6 moderate, 0.6 to 0.8 substantial, above 0.8 near-perfect. The interval is a bootstrap over items, so a small dataset gives a wide one: add labelled items before trusting a narrow difference between judges.
