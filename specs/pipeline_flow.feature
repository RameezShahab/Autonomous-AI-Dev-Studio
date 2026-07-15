# specs/pipeline_flow.feature
# =============================================================================
# Autonomous AI Dev Studio — Behavioral Specification (Source of Truth)
# =============================================================================
# This file defines the canonical behavior of the dev pipeline.
# All implementation code MUST conform to these scenarios.
# Any deviation is a bug, not a feature.
# =============================================================================

Feature: Autonomous Dev Pipeline
  As a user of the AI Dev Studio,
  I want to submit a natural language prompt and receive tested,
  security-reviewed Python code without manual coding.

  # ---------------------------------------------------------------------------
  # Scenario 1: Pipeline Initialization
  # ---------------------------------------------------------------------------

  Scenario: Initialize a pipeline with valid parameters
    Given the system is ready to accept a new project
    When I submit a prompt with the following parameters:
      | parameter              | value                                    |
      | prompt                 | "Build a REST API for a todo list"       |
      | max_iterations         | 3                                        |
      | hitl_spec_review       | false                                    |
      | hitl_delivery          | true                                     |
    Then a new ProjectState should be created with status "received"
    And the ProjectState should contain:
      | field                  | value                                    |
      | project_id             | a valid UUID string                      |
      | raw_prompt             | "Build a REST API for a todo list"       |
      | status                 | "received"                               |
      | current_iteration      | 0                                        |

  Scenario: Reject empty prompt
    When I submit a prompt with text ""
    Then the system should return HTTP 422

  # ---------------------------------------------------------------------------
  # Scenario 2: PM Agent Refinement
  # ---------------------------------------------------------------------------

  Scenario: PM Agent refines a raw prompt into a structured spec
    Given a pipeline is initialized with a valid prompt
    When the orchestrator routes to the PM Agent
    Then the pipeline status should change to "refining"
    And when the PM Agent completes:
      | field                  | constraint                               |
      | title                  | a non-empty string                       |
      | requirements           | a list with >= 1 entry                   |
      | test_cases             | a list with >= 1 entry                   |
    Then the pipeline status should change to "refined"

  # ---------------------------------------------------------------------------
  # Scenario 3: Code Generation
  # ---------------------------------------------------------------------------

  Scenario: Developer Agent generates code from spec
    Given the PM Agent has produced a valid RefinedSpec
    When the orchestrator routes to the Developer Agent
    Then the pipeline status should change to "coding"
    And when the Developer Agent completes:
      | field                  | constraint                               |
      | files                  | a dict with >= 1 entry                   |
      | entry_point            | a key present in files                   |
    Then the pipeline status should change to "coded"

  # ---------------------------------------------------------------------------
  # Scenario 4: Docker Execution — REAL, NOT MOCKED
  # ---------------------------------------------------------------------------

  Scenario: Tester Agent executes code in Docker
    Given the Developer Agent has produced a valid CodeArtifact
    And Docker is running on the host
    When the orchestrator routes to the Tester Agent
    Then the pipeline status should change to "testing"
    And the Tester Agent should:
      | action                                               |
      | Spin up an ephemeral Docker container                |
      | Write code files to /tmp inside the container        |
      | Install any pip dependencies                         |
      | Execute the entry_point file                         |
      | Capture stdout, stderr, and exit code                |
      | Destroy the container (even on failure)              |
    And the TestResult should contain:
      | field                  | constraint                               |
      | exit_code              | an integer                               |
      | verdict                | "pass" or "fail" or "timeout" or "error" |
      | execution_time_ms      | a positive integer                       |

  Scenario: Container security constraints are enforced
    When a container is created for code execution
    Then the following constraints MUST be applied:
      | constraint                    | value                          |
      | --network                     | none (no network access)       |
      | --read-only                   | true (read-only root FS)       |
      | --memory                      | 256m (memory cap)              |
      | --cap-drop                    | ALL (drop all capabilities)    |
      | --security-opt                | no-new-privileges              |

  # ---------------------------------------------------------------------------
  # Scenario 5: Retry Logic
  # ---------------------------------------------------------------------------

  Scenario: Test failure triggers retry
    Given the Tester Agent returns verdict "fail"
    And the current_iteration is less than max_iterations
    When the orchestrator evaluates the result
    Then the pipeline should transition back to "coding"
    And the Developer Agent should receive the test failure feedback
    And current_iteration should increment

  Scenario: Max retries exceeded causes pipeline failure
    Given the current_iteration equals max_iterations
    And the latest test or review has failed
    When the orchestrator evaluates the result
    Then the pipeline status should change to "failed"

  # ---------------------------------------------------------------------------
  # Scenario 6: Security Review
  # ---------------------------------------------------------------------------

  Scenario: Reviewer Agent audits generated code
    Given the Tester Agent returned verdict "pass"
    When the orchestrator routes to the Reviewer Agent
    Then the Reviewer should perform both:
      | analysis_type          | description                              |
      | Tier 1                 | Deterministic regex-based scanning       |
      | Tier 2                 | LLM-based nuanced security analysis      |
    And the ReviewResult should contain:
      | field                  | constraint                               |
      | verdict                | "PASS" or "FAIL" or "WARN"               |
      | checks                 | a list with >= 1 SecurityCheck            |

  Scenario: WARN verdict does not block delivery
    Given the Reviewer Agent returns verdict "WARN"
    Then the pipeline should proceed to the delivery gate

  Scenario: FAIL verdict triggers retry
    Given the Reviewer Agent returns verdict "FAIL"
    And retries remain
    Then the pipeline should transition back to "coding"

  # ---------------------------------------------------------------------------
  # Scenario 7: HITL Delivery Gate
  # ---------------------------------------------------------------------------

  Scenario: Pipeline pauses at HITL delivery gate
    Given all tests pass and review passes
    And hitl_delivery is enabled
    Then the pipeline status should change to "hitl_delivery"
    And the pipeline should pause until human action

  Scenario: Human approves delivery
    Given the pipeline is in "hitl_delivery" state
    When the human calls POST /project/{id}/approve_delivery
    Then the pipeline status should change to "delivered"

  # ---------------------------------------------------------------------------
  # Scenario 8: State Machine Invariants
  # ---------------------------------------------------------------------------

  Scenario: Invalid state transitions are rejected
    Given a pipeline in state "received"
    When a transition to "testing" is attempted
    Then the system should raise StateError

  Scenario: Terminal states are immutable
    Given a pipeline in state "delivered"
    When any state transition is attempted
    Then the system should raise StateError
