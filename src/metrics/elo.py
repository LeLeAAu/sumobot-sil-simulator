# src/metrics/elo.py

class EloSystem:
    """
    Hệ thống tính toán điểm số ELO chuẩn.
    Đóng gói logic toán học để tách biệt khỏi pipeline chạy tournament.
    """
    def __init__(self, base_elo: float = 1200.0, k_factor: float = 32.0):
        self.base_elo = base_elo
        self.k_factor = k_factor

    def calculate_expected(self, rating_a: float, rating_b: float) -> float:
        """Tính xác suất chiến thắng của A trước B."""
        return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))

    def update_ratings(self, rating_a: float, rating_b: float, score_a: float) -> tuple[float, float]:
        """
        Cập nhật ELO cho cả 2 bên sau một trận đấu.
        :param score_a: 1.0 (A thắng), 0.0 (B thắng), 0.5 (Hòa)
        :return: (new_rating_a, new_rating_b)
        """
        expected_a = self.calculate_expected(rating_a, rating_b)
        new_ra = rating_a + self.k_factor * (score_a - expected_a)

        expected_b = 1.0 - expected_a
        score_b = 1.0 - score_a
        new_rb = rating_b + self.k_factor * (score_b - expected_b)

        return new_ra, new_rb