-- Independent SQL version of the main live-queue features for ONE call.
-- Used by src/04_features.py to cross-check the vectorised Python code.
-- Parameters: :t (time the call was received), :t_minus_3h, :t_minus_1h,
--             :t_minus_12h, :station_id
-- Only rows received strictly before :t are counted, and a row counts as
-- "waiting" only if its dispatch time is later than :t.
SELECT
  (SELECT COUNT(*) FROM incidents
     WHERE service = 'ambulance' AND received_at < :t AND received_at > :t_minus_3h
       AND dispatched_at > :t)                                   AS q_waiting,
  (SELECT COUNT(*) FROM incidents
     WHERE service = 'ambulance' AND received_at < :t AND received_at > :t_minus_3h
       AND dispatched_at > :t AND station_id = :station_id)      AS q_waiting_station,
  (SELECT COUNT(*) FROM incidents
     WHERE service = 'ambulance' AND received_at < :t
       AND received_at >= :t_minus_1h)                           AS calls_last_hour,
  (SELECT COUNT(*) FROM incidents
     WHERE service = 'fire' AND received_at < :t AND received_at > :t_minus_12h
       AND COALESCE(closed_at, available_at, arrived_at, mobile_at, dispatched_at,
                    received_at) > :t)                           AS fire_open
