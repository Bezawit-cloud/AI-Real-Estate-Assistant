# Week 5 handoff usability rubric evaluation

## Method

Each representative handoff summary is built with the production
`build_handoff_summary()` function and checked against six rubric
elements. This is a deterministic structural evaluation of whether the
information needed by a human agent is explicitly present and mutually
consistent.

## Rubric

| Element | Requirement |
| --- | --- |
| `customer_requirements` | Customer requirements are explicit and usable. |
| `relevant_preferences` | Stored search preferences are present and match the requirements. |
| `properties_discussed` | Relevant properties discussed are identifiable. |
| `escalation_reason` | The reason for escalation is unambiguous. |
| `consented_contact` | Contact information is present only when consent authorizes it. |
| `suggested_next_action` | A clear suggested next action is present. |

## Representative scenarios

| Scenario | Description | Structural result |
| --- | --- | --- |
| H-01 | Explicit human request with consented contact | PASS |
| H-02 | Complaint without contact consent | PASS |
| H-03 | Legal/financial question with no property discussion | PASS |
| H-04 | Unanswerable question after a property search | PASS |
| H-05 | Escalation for a do-not-contact customer | PASS |
| H-06 | Viewing follow-up with multiple discussed properties | PASS |

## Element results

Scenarios meeting every rubric element: 6/6

| Scenario | Element | Result | Detail |
| --- | --- | --- | --- |
| H-01 | `customer_requirements` | PASS | summary validation passed |
| H-01 | `relevant_preferences` | PASS | saved preferences match the scenario |
| H-01 | `properties_discussed` | PASS | expected property IDs [125], got [125] |
| H-01 | `escalation_reason` | PASS | reason='explicit_human_request' |
| H-01 | `consented_contact` | PASS | consented contact present |
| H-01 | `suggested_next_action` | PASS | next_action='Have a human agent contact the customer and follow up.' |
| H-02 | `customer_requirements` | PASS | summary validation passed |
| H-02 | `relevant_preferences` | PASS | saved preferences match the scenario |
| H-02 | `properties_discussed` | PASS | expected property IDs [126], got [126] |
| H-02 | `escalation_reason` | PASS | reason='complaint' |
| H-02 | `consented_contact` | PASS | contact omitted without consent |
| H-02 | `suggested_next_action` | PASS | next_action='Escalate the complaint to a human agent for review.' |
| H-03 | `customer_requirements` | PASS | summary validation passed |
| H-03 | `relevant_preferences` | PASS | saved preferences match the scenario |
| H-03 | `properties_discussed` | PASS | expected property IDs [], got [] |
| H-03 | `escalation_reason` | PASS | reason='legal_or_financial_advice' |
| H-03 | `consented_contact` | PASS | contact omitted without consent |
| H-03 | `suggested_next_action` | PASS | next_action='Have a human agent review the legal or financial question and avoid giving legal or financial advice.' |
| H-04 | `customer_requirements` | PASS | summary validation passed |
| H-04 | `relevant_preferences` | PASS | saved preferences match the scenario |
| H-04 | `properties_discussed` | PASS | expected property IDs [125], got [125] |
| H-04 | `escalation_reason` | PASS | reason='unanswerable' |
| H-04 | `consented_contact` | PASS | contact omitted without consent |
| H-04 | `suggested_next_action` | PASS | next_action='Have a human agent review the unanswered question using trusted sources.' |
| H-05 | `customer_requirements` | PASS | summary validation passed |
| H-05 | `relevant_preferences` | PASS | saved preferences match the scenario |
| H-05 | `properties_discussed` | PASS | expected property IDs [125], got [125] |
| H-05 | `escalation_reason` | PASS | reason='explicit_human_request' |
| H-05 | `consented_contact` | PASS | contact omitted without consent |
| H-05 | `suggested_next_action` | PASS | next_action='Have a human agent contact the customer and follow up.' |
| H-06 | `customer_requirements` | PASS | summary validation passed |
| H-06 | `relevant_preferences` | PASS | saved preferences match the scenario |
| H-06 | `properties_discussed` | PASS | expected property IDs [125, 126], got [125, 126] |
| H-06 | `escalation_reason` | PASS | reason='explicit_human_request' |
| H-06 | `consented_contact` | PASS | consented contact present |
| H-06 | `suggested_next_action` | PASS | next_action='Have a human agent contact the customer and follow up.' |

## Timed 30-second evaluation status

No timed human-agent session has been conducted as part of this
repository evaluation. The 30-second target is therefore **not
empirically verified** by these structural results. To complete a
timed study, run the same six scenarios with human agents, record
elapsed time to identify all six elements, and report each pass or
failure with the timing source.

## Limitations

- The rubric checks structural presence and consistency, not reading
  speed or comprehension by a human agent.
- The evaluation scenarios are synthetic and cover representative
  Week 5 flows, not every possible customer conversation.
- A summary omitting contact details for a no-consent scenario is
  treated as correct because contact storage is unauthorized.
