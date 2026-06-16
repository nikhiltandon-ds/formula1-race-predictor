-- Formula 1 Race Predictor database schema and feature view
-- This SQL file mirrors the project pipeline for interview/demo purposes.

CREATE TABLE drivers (
    driver_id INT PRIMARY KEY,
    driver_ref VARCHAR(50),
    driver_name VARCHAR(100),
    nationality VARCHAR(50)
);

CREATE TABLE constructors (
    constructor_id INT PRIMARY KEY,
    constructor_ref VARCHAR(50),
    team_name VARCHAR(100),
    nationality VARCHAR(50)
);

CREATE TABLE races (
    race_id INT PRIMARY KEY,
    year INT,
    round INT,
    circuit_id INT,
    race_name VARCHAR(100),
    race_date DATE
);

CREATE TABLE race_results (
    result_id INT PRIMARY KEY,
    race_id INT,
    driver_id INT,
    constructor_id INT,
    grid_position INT,
    final_position INT,
    points_earned FLOAT,
    status_id INT,
    FOREIGN KEY (race_id) REFERENCES races(race_id),
    FOREIGN KEY (driver_id) REFERENCES drivers(driver_id),
    FOREIGN KEY (constructor_id) REFERENCES constructors(constructor_id)
);

CREATE VIEW vw_f1_ml_feature_matrix AS
WITH historical_accumulations AS (
    SELECT
        rr.race_id,
        rr.driver_id,
        rr.constructor_id,
        rr.grid_position,
        rr.final_position,
        rr.points_earned,
        r.year,
        r.round,
        r.circuit_id,
        CASE WHEN rr.final_position = 1 THEN 1 ELSE 0 END AS is_victory,
        SUM(rr.points_earned) OVER (
            PARTITION BY r.year, rr.driver_id
            ORDER BY r.round
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS rolling_driver_season_points,
        SUM(rr.points_earned) OVER (
            PARTITION BY r.year, rr.constructor_id
            ORDER BY r.round
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS rolling_constructor_season_points,
        SUM(CASE WHEN rr.final_position = 1 THEN 1 ELSE 0 END) OVER (
            PARTITION BY rr.driver_id
            ORDER BY r.year, r.round
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS career_driver_wins
    FROM race_results rr
    JOIN races r ON rr.race_id = r.race_id
)
SELECT
    ha.race_id,
    ha.year,
    ha.round,
    ha.circuit_id,
    d.driver_name,
    c.team_name,
    ha.grid_position AS grid,
    COALESCE(ha.rolling_driver_season_points, 0) AS driver_season_points,
    COALESCE(ha.rolling_constructor_season_points, 0) AS constructor_season_points,
    COALESCE(ha.career_driver_wins, 0) AS driver_career_wins,
    ha.is_victory AS target_label
FROM historical_accumulations ha
JOIN drivers d ON ha.driver_id = d.driver_id
JOIN constructors c ON ha.constructor_id = c.constructor_id;
