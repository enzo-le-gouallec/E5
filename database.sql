
CREATE DATABASE feedback_debug;

\c feedback_debug;

CREATE TABLE feedback (
    id SERIAL PRIMARY KEY,                 
    prediction TEXT NOT NULL,               
    feedback TEXT NOT NULL,                 
    created_at TIMESTAMP DEFAULT NOW(),
    confidence FLOAT NOT NULL
);

CREATE TABLE image (
    id SERIAL PRIMARY KEY,
    data BYTEA NOT NULL,
    feedback_id INTEGER UNIQUE REFERENCES feedback(id)
);

