from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('backend', '0072_pluginrun_requeue'),
    ]

    operations = [
        migrations.AlterField(
            model_name='pluginrunresult',
            name='type',
            field=models.CharField(choices=[('V', 'VIDEO'), ('I', 'IMAGES'), ('S', 'SCALAR'), ('TL', 'LIST'), ('TD', 'DICT'), ('H', 'HIST'), ('SH', 'SHOTS'), ('R', 'RGB_HIST'), ('CL', 'CLUSTER'), ('FA', 'FACE'), ('E', 'IMAGE_EMBEDDINGS'), ('B', 'BBOXES'), ('P', 'POS'), ('FL', 'FL'), ('KPI', 'KPI'), ('NPY', 'NPY'), ('RID', 'RID'), ('TID', 'TID'), ('COC', 'COCO')], default='S', max_length=3),
        ),
    ]