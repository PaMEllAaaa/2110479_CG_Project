"""CPU reference tests for the discrete pressure-projection operators."""

import math
import unittest


GRID_SIZE = 12
DT = 0.1
ITERATIONS = 300
AIR = 0
FLUID = 1
SOLID = 2
NEIGHBOR_OFFSETS = (
    (1, 0, 0), (-1, 0, 0),
    (0, 1, 0), (0, -1, 0),
    (0, 0, 1), (0, 0, -1),
)


def flatten(x, y, z, dimensions):
    size_x, size_y, _ = dimensions
    return x + size_x * (y + size_y * z)


def cell_coordinates(index, dimensions):
    size_x, size_y, _ = dimensions
    return (
        index % size_x,
        (index // size_x) % size_y,
        index // (size_x * size_y),
    )


def in_bounds(cell, dimensions):
    return all(
        0 <= coordinate < size
        for coordinate, size in zip(cell, dimensions)
    )


def divergence(velocity, cell_types, dimensions, grid_spacing=1.0):
    result = [0.0] * len(velocity)
    for index, cell_type in enumerate(cell_types):
        if cell_type != FLUID:
            continue

        x, y, z = cell_coordinates(index, dimensions)
        previous_components = []
        for previous, axis in (
            ((x - 1, y, z), 0),
            ((x, y - 1, z), 1),
            ((x, y, z - 1), 2),
        ):
            previous_index = (
                flatten(*previous, dimensions)
                if in_bounds(previous, dimensions)
                else None
            )
            previous_components.append(
                velocity[previous_index][axis]
                if previous_index is not None
                and cell_types[previous_index] == FLUID
                else 0.0
            )

        result[index] = sum(
            velocity[index][axis] - previous_components[axis]
            for axis in range(3)
        ) / grid_spacing
    return result


def pressure_solve(
    divergence_values,
    cell_types,
    dimensions,
    iterations,
    dt=DT,
    grid_spacing=1.0,
):
    pressure = [0.0] * len(divergence_values)

    for _ in range(iterations):
        next_pressure = [0.0] * len(pressure)
        for index, cell_type in enumerate(cell_types):
            if cell_type != FLUID:
                continue

            cell = cell_coordinates(index, dimensions)
            pressure_sum = 0.0
            diagonal = 0
            for offset in NEIGHBOR_OFFSETS:
                neighbor = tuple(
                    coordinate + delta
                    for coordinate, delta in zip(cell, offset)
                )
                if not in_bounds(neighbor, dimensions):
                    continue

                neighbor_index = flatten(*neighbor, dimensions)
                neighbor_type = cell_types[neighbor_index]
                if neighbor_type == FLUID:
                    pressure_sum += pressure[neighbor_index]
                    diagonal += 1
                elif neighbor_type == AIR and offset in (
                    (1, 0, 0), (0, 1, 0), (0, 0, 1)
                ):
                    diagonal += 1

            if diagonal:
                rhs = (
                    divergence_values[index]
                    * grid_spacing
                    * grid_spacing
                    / dt
                )
                next_pressure[index] = (pressure_sum - rhs) / diagonal
        pressure = next_pressure
    return pressure


def project(
    velocity,
    pressure,
    cell_types,
    dimensions,
    dt=DT,
    grid_spacing=1.0,
):
    result = [component[:] for component in velocity]
    for index, cell_type in enumerate(cell_types):
        if cell_type != FLUID:
            continue

        cell = cell_coordinates(index, dimensions)
        center_pressure = pressure[index]
        for axis in range(3):
            neighbor = tuple(
                coordinate + (1 if direction == axis else 0)
                for direction, coordinate in enumerate(cell)
            )
            neighbor_pressure = center_pressure
            if in_bounds(neighbor, dimensions):
                neighbor_index = flatten(*neighbor, dimensions)
                neighbor_type = cell_types[neighbor_index]
                if neighbor_type == FLUID:
                    neighbor_pressure = pressure[neighbor_index]
                elif neighbor_type == AIR:
                    neighbor_pressure = 0.0

            result[index][axis] -= (
                dt
                * (neighbor_pressure - center_pressure)
                / grid_spacing
            )
    return result


def pressure_residual_rms(
    divergence_values,
    pressure,
    cell_types,
    dimensions,
    dt=DT,
    grid_spacing=1.0,
):
    residuals = []
    for index, cell_type in enumerate(cell_types):
        if cell_type != FLUID:
            continue

        cell = cell_coordinates(index, dimensions)
        pressure_sum = 0.0
        diagonal = 0
        for offset in NEIGHBOR_OFFSETS:
            neighbor = tuple(
                coordinate + delta
                for coordinate, delta in zip(cell, offset)
            )
            if not in_bounds(neighbor, dimensions):
                continue

            neighbor_index = flatten(*neighbor, dimensions)
            neighbor_type = cell_types[neighbor_index]
            if neighbor_type == FLUID:
                pressure_sum += pressure[neighbor_index]
                diagonal += 1
            elif neighbor_type == AIR and offset in (
                (1, 0, 0), (0, 1, 0), (0, 0, 1)
            ):
                diagonal += 1

        if diagonal:
            rhs = (
                divergence_values[index]
                * grid_spacing
                * grid_spacing
                / dt
            )
            residuals.append(diagonal * pressure[index] - pressure_sum + rhs)

    return rms(residuals)


def rms(values):
    return math.sqrt(sum(value * value for value in values) / len(values))


def masked_domain(dimensions):
    size_x, size_y, size_z = dimensions
    cell_types = [AIR] * (size_x * size_y * size_z)
    for z in range(2, size_z - 2):
        for y in range(2, size_y - 2):
            for x in range(2, size_x - 2):
                cell_types[flatten(x, y, z, dimensions)] = FLUID

    # Solid walls enclose most of the fluid block; one air face anchors pressure.
    for z in range(1, size_z - 1):
        for y in range(1, size_y - 1):
            for x in range(1, size_x - 1):
                if x in (1, size_x - 2) or y in (1, size_y - 2) or z in (1, size_z - 2):
                    cell_types[flatten(x, y, z, dimensions)] = SOLID
    for z in range(2, size_z - 2):
        for y in range(2, size_y - 2):
            cell_types[flatten(size_x - 3, y, z, dimensions)] = AIR
    return cell_types


class PressureSolverTest(unittest.TestCase):
    def test_projection_reduces_divergence(self):
        dimensions = (GRID_SIZE, GRID_SIZE, GRID_SIZE)
        cell_types = [FLUID] * (GRID_SIZE ** 3)
        velocity = []
        for z in range(GRID_SIZE):
            for y in range(GRID_SIZE):
                for x in range(GRID_SIZE):
                    velocity.append([
                        math.sin(math.pi * x / (GRID_SIZE - 1))
                        * math.cos(math.pi * y / (GRID_SIZE - 1))
                        * math.cos(math.pi * z / (GRID_SIZE - 1)),
                        math.sin(math.pi * y / (GRID_SIZE - 1))
                        * math.cos(math.pi * x / (GRID_SIZE - 1))
                        * math.cos(math.pi * z / (GRID_SIZE - 1)),
                        math.sin(math.pi * z / (GRID_SIZE - 1))
                        * math.cos(math.pi * x / (GRID_SIZE - 1))
                        * math.cos(math.pi * y / (GRID_SIZE - 1)),
                    ])

        before = rms(divergence(velocity, cell_types, dimensions))
        pressure = pressure_solve(
            divergence(velocity, cell_types, dimensions),
            cell_types,
            dimensions,
            ITERATIONS,
        )
        after = rms(
            divergence(
                project(velocity, pressure, cell_types, dimensions),
                cell_types,
                dimensions,
            )
        )

        self.assertGreater(before, 0.0)
        self.assertLess(after, before * 0.01)

    def test_pressure_residual_decreases_with_more_iterations(self):
        dimensions = (8, 8, 8)
        cell_types = masked_domain(dimensions)
        divergence_values = [
            math.sin(index * 0.37) if cell_type == FLUID else 0.0
            for index, cell_type in enumerate(cell_types)
        ]

        residuals = []
        for iterations in (1, 10, 50):
            pressure = pressure_solve(
                divergence_values,
                cell_types,
                dimensions,
                iterations,
            )
            residuals.append(
                pressure_residual_rms(
                    divergence_values,
                    pressure,
                    cell_types,
                    dimensions,
                )
            )

        self.assertGreater(residuals[0], residuals[1])
        self.assertGreater(residuals[1], residuals[2])

    def test_projection_reduces_divergence_with_air_and_solid_cells(self):
        dimensions = (8, 8, 8)
        cell_types = masked_domain(dimensions)
        velocity = [
            [
                math.sin(index * 0.11),
                math.cos(index * 0.17),
                math.sin(index * 0.23),
            ]
            for index in range(len(cell_types))
        ]
        divergence_values = divergence(velocity, cell_types, dimensions)
        before = rms([
            value
            for value, cell_type in zip(divergence_values, cell_types)
            if cell_type == FLUID
        ])
        pressure = pressure_solve(
            divergence_values,
            cell_types,
            dimensions,
            iterations=50,
        )
        projected_divergence = divergence(
            project(velocity, pressure, cell_types, dimensions),
            cell_types,
            dimensions,
        )
        after = rms([
            value
            for value, cell_type in zip(projected_divergence, cell_types)
            if cell_type == FLUID
        ])

        self.assertLess(after, before * 0.01)

    def test_air_and_solid_neighbors_have_different_pressure_boundaries(self):
        dimensions = (3, 3, 3)
        center = flatten(1, 1, 1, dimensions)
        divergence_values = [0.0] * 27
        divergence_values[center] = 2.0

        all_solid = [SOLID] * 27
        all_solid[center] = FLUID
        solid_pressure = pressure_solve(
            divergence_values, all_solid, dimensions, iterations=1
        )
        self.assertEqual(solid_pressure[center], 0.0)

        with_air_neighbor = all_solid[:]
        air_neighbor = flatten(2, 1, 1, dimensions)
        with_air_neighbor[air_neighbor] = AIR
        air_pressure = pressure_solve(
            divergence_values, with_air_neighbor, dimensions, iterations=1
        )
        self.assertAlmostEqual(air_pressure[center], -2.0 / DT)

        with_negative_air_neighbor = all_solid[:]
        negative_air_neighbor = flatten(0, 1, 1, dimensions)
        with_negative_air_neighbor[negative_air_neighbor] = AIR
        negative_air_pressure = pressure_solve(
            divergence_values,
            with_negative_air_neighbor,
            dimensions,
            iterations=1,
        )
        self.assertEqual(negative_air_pressure[center], 0.0)

    def test_nonfluid_pressure_and_velocity_are_not_updated(self):
        dimensions = (3, 3, 3)
        cell_types = [SOLID] * 27
        center = flatten(1, 1, 1, dimensions)
        cell_types[center] = FLUID
        velocity = [[1.0, -2.0, 3.0] for _ in cell_types]
        divergence_values = [0.0] * len(cell_types)
        pressure = pressure_solve(
            divergence_values,
            cell_types,
            dimensions,
            iterations=2,
        )
        projected = project(
            velocity, pressure, cell_types, dimensions
        )

        for index, cell_type in enumerate(cell_types):
            if cell_type != FLUID:
                self.assertEqual(pressure[index], 0.0)
                self.assertEqual(projected[index], velocity[index])

    def test_projection_is_invariant_to_dt_scaling_at_fixed_iterations(self):
        dimensions = (8, 8, 8)
        cell_types = masked_domain(dimensions)
        velocity = [
            [
                math.sin(index * 0.11),
                math.cos(index * 0.17),
                math.sin(index * 0.23),
            ]
            for index in range(len(cell_types))
        ]
        divergence_values = divergence(velocity, cell_types, dimensions)

        projections = []
        for dt in (0.1, 0.5):
            pressure = pressure_solve(
                divergence_values,
                cell_types,
                dimensions,
                iterations=50,
                dt=dt,
            )
            projections.append(
                project(
                    velocity,
                    pressure,
                    cell_types,
                    dimensions,
                    dt=dt,
                )
            )

        max_difference = max(
            abs(a - b)
            for first, second in zip(*projections)
            for a, b in zip(first, second)
        )
        self.assertLess(max_difference, 1e-12)


if __name__ == "__main__":
    unittest.main()
