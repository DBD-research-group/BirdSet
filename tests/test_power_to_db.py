import pytest
import torch


@pytest.mark.parametrize(
    "ref, top_db", [(1.0, 40), (torch.max, None), (torch.mean, 40)]
)
def test_power_to_db_is_independent_of_batch(ref, top_db):
    from birdset.datamodule.components.augmentations import PowerToDB

    convert = PowerToDB(ref=ref, top_db=top_db)
    quiet = torch.tensor([[1e-10, 1e-7], [1e-8, 1e-6]])
    loud = quiet * 1e8
    batch = torch.stack([quiet, loud])
    expected = torch.stack([convert(quiet), convert(loud)])

    # Only the data module retains the channel axis.
    torch.testing.assert_close(convert(batch), expected)
    torch.testing.assert_close(convert(batch[:, None]), expected[:, None])


def test_power_to_db_shares_the_reference_and_floor_across_channels():
    from birdset.datamodule.components.augmentations import PowerToDB

    convert = PowerToDB(ref=torch.max, top_db=20)
    power = torch.tensor([[1e-6, 1e-9], [1.0, 0.1]])[:, :, None, None]
    expected = torch.tensor([[0.0, -20.0], [0.0, -10.0]])[:, :, None, None]

    torch.testing.assert_close(convert(power), expected)
